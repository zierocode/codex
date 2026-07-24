use std::collections::BTreeMap;
use std::collections::hash_map::DefaultHasher;
use std::fmt::Write as _;
use std::fs::File;
use std::fs::OpenOptions;
use std::hash::Hash;
use std::hash::Hasher;
use std::io::Read;
use std::io::Write;
use std::num::NonZeroUsize;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::Weak;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::SystemTime;

use crate::McpRuntimeContext;
use crate::ToolInfo;
use codex_config::McpServerConfig;
use codex_config::McpServerTransportConfig;
use codex_exec_server::Environment;
use lru::LruCache;
use rmcp::model::ElicitationCapability;
use sha1::Digest;
use sha1::Sha1;
use tokio::time::Instant;

const TOOL_CATALOG_CACHE_CAPACITY: usize = 32;
const TOOL_CATALOG_CACHE_TTL: Duration = Duration::from_secs(30 * 60);
const TOOL_CATALOG_CACHE_SCHEMA_VERSION: u8 = 1;
const TOOL_CATALOG_CACHE_MAX_BYTES: u64 = 16 * 1024 * 1024;
static NEXT_CACHE_WRITE_ID: AtomicU64 = AtomicU64::new(0);

/// Process-scoped cache of recent reusable tool definitions for MCP servers.
#[derive(Clone)]
pub struct McpToolCatalogCache {
    entries: Arc<Mutex<LruCache<ToolCatalogIdentity, Arc<ToolCatalogCacheEntry>>>>,
}

impl Default for McpToolCatalogCache {
    fn default() -> Self {
        Self {
            entries: Arc::new(Mutex::new(LruCache::new(
                NonZeroUsize::new(TOOL_CATALOG_CACHE_CAPACITY).unwrap_or(NonZeroUsize::MIN),
            ))),
        }
    }
}

struct ToolCatalogCacheEntry {
    state: Mutex<ToolCatalogCacheState>,
    next_fetch_generation: AtomicU64,
    persistence_path: Option<PathBuf>,
}

#[derive(Default)]
struct ToolCatalogCacheState {
    snapshot: Option<ToolCatalogSnapshot>,
    last_accepted_generation: u64,
    disabled_by_server: bool,
}

struct ToolCatalogSnapshot {
    tools: Vec<ToolInfo>,
    published_at: Instant,
}

#[derive(Clone)]
pub(crate) struct McpToolCatalogCacheContext {
    entry: Arc<ToolCatalogCacheEntry>,
}

pub(crate) enum McpToolCatalogPersistence {
    Disabled,
    Enabled { codex_home: PathBuf },
}

pub(crate) struct McpToolCatalogFetchTicket {
    generation: u64,
}

#[derive(serde::Deserialize, serde::Serialize)]
struct ToolCatalogDiskCache {
    schema_version: u8,
    tools: Vec<ToolInfo>,
}

impl McpToolCatalogCache {
    pub(crate) fn context(
        &self,
        server_name: &str,
        config: &McpServerConfig,
        runtime_context: &McpRuntimeContext,
        resolved_environment: Option<&Arc<Environment>>,
        client_elicitation_capability: &ElicitationCapability,
        supports_openai_form_elicitation: bool,
        persistence: McpToolCatalogPersistence,
    ) -> Option<McpToolCatalogCacheContext> {
        let identity = ToolCatalogIdentity::new(
            server_name,
            config,
            runtime_context,
            resolved_environment,
            client_elicitation_capability,
            supports_openai_form_elicitation,
        )?;
        let persistence_path = match persistence {
            McpToolCatalogPersistence::Disabled => None,
            McpToolCatalogPersistence::Enabled { codex_home } => Some(
                codex_home
                    .join("cache/mcp_tool_catalog")
                    .join(format!("{}.json", identity.persistence_key())),
            ),
        };
        let entry = lock_unpoisoned(&self.entries)
            .get_or_insert(identity, || {
                Arc::new(ToolCatalogCacheEntry::new(persistence_path))
            })
            .clone();
        Some(McpToolCatalogCacheContext { entry })
    }
}

impl ToolCatalogCacheEntry {
    fn new(persistence_path: Option<PathBuf>) -> Self {
        let snapshot = persistence_path
            .as_deref()
            .and_then(load_persisted_snapshot);
        Self {
            state: Mutex::new(ToolCatalogCacheState {
                snapshot,
                ..Default::default()
            }),
            next_fetch_generation: AtomicU64::new(0),
            persistence_path,
        }
    }
}

impl McpToolCatalogCacheContext {
    pub(crate) fn has_tools(&self) -> bool {
        self.current_tools().is_some()
    }

    pub(crate) fn current_tools(&self) -> Option<Vec<ToolInfo>> {
        lock_unpoisoned(&self.entry.state)
            .snapshot
            .as_ref()
            .filter(|snapshot| snapshot.published_at.elapsed() <= TOOL_CATALOG_CACHE_TTL)
            .map(|snapshot| snapshot.tools.clone())
    }

    pub(crate) fn begin_fetch(&self) -> McpToolCatalogFetchTicket {
        McpToolCatalogFetchTicket {
            generation: self
                .entry
                .next_fetch_generation
                .fetch_add(1, Ordering::Relaxed)
                + 1,
        }
    }

    pub(crate) fn disable(&self) {
        let mut state = lock_unpoisoned(&self.entry.state);
        state.disabled_by_server = true;
        state.snapshot = None;
    }

    pub(crate) fn publish_if_newest(&self, ticket: McpToolCatalogFetchTicket, tools: &[ToolInfo]) {
        let mut state = lock_unpoisoned(&self.entry.state);
        if state.disabled_by_server || ticket.generation <= state.last_accepted_generation {
            return;
        }

        let mut tools = tools.to_vec();
        for tool in &mut tools {
            // Initialize instructions belong to one live connection and must not cross sessions.
            tool.namespace_description = None;
            // Tool annotations affect approval and parallelism decisions, so only the live
            // connection may supply them.
            tool.tool.annotations = None;
        }
        state.last_accepted_generation = ticket.generation;
        state.snapshot = Some(ToolCatalogSnapshot {
            tools: tools.clone(),
            published_at: Instant::now(),
        });
        drop(state);
        if let Some(path) = self.entry.persistence_path.as_deref()
            && let Err(error) = persist_snapshot(path, &tools)
        {
            tracing::warn!(
                cache_path = %path.display(),
                "failed to persist MCP tool catalog cache: {error}"
            );
        }
    }
}

fn load_persisted_snapshot(path: &Path) -> Option<ToolCatalogSnapshot> {
    let mut file = File::open(path).ok()?;
    let metadata = file.metadata().ok()?;
    if metadata.len() > TOOL_CATALOG_CACHE_MAX_BYTES {
        return None;
    }
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    Read::by_ref(&mut file)
        .take(TOOL_CATALOG_CACHE_MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() as u64 > TOOL_CATALOG_CACHE_MAX_BYTES {
        return None;
    }
    let cache: ToolCatalogDiskCache = serde_json::from_slice(&bytes).ok()?;
    if cache.schema_version != TOOL_CATALOG_CACHE_SCHEMA_VERSION {
        return None;
    }
    let age = SystemTime::now()
        .duration_since(metadata.modified().ok()?)
        .unwrap_or_default();
    if age > TOOL_CATALOG_CACHE_TTL {
        return None;
    }
    Some(ToolCatalogSnapshot {
        tools: cache.tools,
        published_at: Instant::now().checked_sub(age).unwrap_or_else(Instant::now),
    })
}

fn persist_snapshot(path: &Path, tools: &[ToolInfo]) -> std::io::Result<()> {
    let parent = path.parent().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "cache path has no parent")
    })?;
    std::fs::create_dir_all(parent)?;
    let bytes = serde_json::to_vec_pretty(&ToolCatalogDiskCache {
        schema_version: TOOL_CATALOG_CACHE_SCHEMA_VERSION,
        tools: tools.to_vec(),
    })
    .map_err(std::io::Error::other)?;
    if bytes.len() as u64 > TOOL_CATALOG_CACHE_MAX_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "MCP tool catalog cache exceeds size limit",
        ));
    }
    let write_id = NEXT_CACHE_WRITE_ID.fetch_add(1, Ordering::Relaxed);
    let temporary_path = parent.join(format!(
        ".mcp-tool-catalog-{}-{write_id}.tmp",
        std::process::id()
    ));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut temporary = options.open(&temporary_path)?;
    let write_result = (|| {
        temporary.write_all(&bytes)?;
        temporary.sync_all()?;
        std::fs::rename(&temporary_path, path)
    })();
    if write_result.is_err() {
        let _ = std::fs::remove_file(&temporary_path);
    }
    write_result
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

struct ToolCatalogIdentity {
    server_name: String,
    transport: ToolCatalogTransportIdentity,
    environment: Option<Weak<Environment>>,
    local_stdio_fallback_cwd: Option<PathBuf>,
}

impl PartialEq for ToolCatalogIdentity {
    fn eq(&self, other: &Self) -> bool {
        self.server_name == other.server_name
            && self.transport == other.transport
            && self.local_stdio_fallback_cwd == other.local_stdio_fallback_cwd
            && match (&self.environment, &other.environment) {
                (Some(environment), Some(other)) => Weak::ptr_eq(environment, other),
                (None, None) => true,
                _ => false,
            }
    }
}

impl Eq for ToolCatalogIdentity {}

impl Hash for ToolCatalogIdentity {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.server_name.hash(state);
        self.transport.hash(state);
        self.local_stdio_fallback_cwd.hash(state);
        self.environment
            .as_ref()
            .map(|environment| Weak::as_ptr(environment) as usize)
            .hash(state);
    }
}

impl ToolCatalogIdentity {
    fn new(
        server_name: &str,
        config: &McpServerConfig,
        runtime_context: &McpRuntimeContext,
        environment: Option<&Arc<Environment>>,
        client_elicitation_capability: &ElicitationCapability,
        supports_openai_form_elicitation: bool,
    ) -> Option<Self> {
        let transport = ToolCatalogTransportIdentity::new(
            config,
            client_elicitation_capability,
            supports_openai_form_elicitation,
        )?;
        Some(Self {
            server_name: server_name.to_string(),
            transport,
            environment: environment.map(Arc::downgrade),
            local_stdio_fallback_cwd: matches!(
                &config.transport,
                McpServerTransportConfig::Stdio { cwd: None, .. }
            )
            .then(|| runtime_context.local_stdio_fallback_cwd()),
        })
    }

    fn persistence_key(&self) -> String {
        let mut hasher = Sha1::new();
        hasher.update(self.server_name.as_bytes());
        match &self.transport {
            ToolCatalogTransportIdentity::Stdio { fingerprint } => {
                hasher.update(fingerprint);
            }
        }
        let mut cwd_hasher = DefaultHasher::new();
        self.local_stdio_fallback_cwd.hash(&mut cwd_hasher);
        hasher.update(cwd_hasher.finish().to_le_bytes());
        hasher
            .finalize()
            .iter()
            .fold(String::with_capacity(40), |mut encoded, byte| {
                let _ = write!(encoded, "{byte:02x}");
                encoded
            })
    }
}

#[derive(PartialEq, Eq, Hash)]
enum ToolCatalogTransportIdentity {
    Stdio { fingerprint: [u8; 20] },
}

impl ToolCatalogTransportIdentity {
    fn new(
        config: &McpServerConfig,
        client_elicitation_capability: &ElicitationCapability,
        supports_openai_form_elicitation: bool,
    ) -> Option<Self> {
        let McpServerTransportConfig::Stdio {
            command,
            args,
            env,
            env_vars,
            cwd,
        } = &config.transport
        else {
            // HTTP catalogs need a canonical resolved-auth identity before they can be shared.
            return None;
        };
        if env_vars
            .iter()
            .any(codex_config::McpServerEnvVar::is_remote_source)
        {
            return None;
        }

        let mut hasher = Sha1::new();
        let env = env.as_ref().map(|env| {
            env.iter()
                .map(|(key, value)| (key.as_str(), value.as_str()))
                .collect::<BTreeMap<_, _>>()
        });
        hasher.update(
            serde_json::to_vec(&(
                command,
                args,
                env,
                env_vars,
                cwd,
                &config.environment_id,
                client_elicitation_capability,
                supports_openai_form_elicitation,
            ))
            .ok()?,
        );
        for env_var in env_vars {
            hasher.update(env_var.name().as_bytes());
            let mut value_hasher = DefaultHasher::new();
            std::env::var_os(env_var.name()).hash(&mut value_hasher);
            hasher.update(value_hasher.finish().to_le_bytes());
        }

        Some(Self::Stdio {
            fingerprint: hasher.finalize().into(),
        })
    }
}
