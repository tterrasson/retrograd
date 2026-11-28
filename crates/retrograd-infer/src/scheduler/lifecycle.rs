//! Lifecycle and introspection: pool `initialize`, adapter load/unload and
//! retirement, prefix pinning and retentions under the backend's cache
//! key, the backend accessors, and the stats reports.

use super::*;

impl<B: DecodeBackend> Scheduler<B> {
    pub fn new(backend: B, mut options: SchedulerOptions) -> Self {
        options.queue_capacity = options.queue_capacity.max(1);
        let n_batch = options.n_batch.max(1);
        Self {
            backend,
            options,
            queue: VecDeque::new(),
            live: Vec::new(),
            n_slots: 0,
            next_request_id: 1,
            out: StepOutput::with_capacity(n_batch, 0),
            scratch: Vec::with_capacity(n_batch),
            decode_cursor: 0,
            prefill_turn: false,
            kv: PrefixTree::new(),
            kv_key: None,
            kv_stats: KvStats::default(),
            retained: HashMap::new(),
            active_adapter: None,
            row_adapters: HashMap::new(),
            retiring: Vec::new(),
            unloaded_adapters: HashSet::new(),
        }
    }

    /// The prefix-cache counters (hits, prefilled vs prompt cells, evictions,
    /// swaps, live tree size).
    pub fn kv_stats(&self) -> KvStats {
        KvStats {
            nodes: self.kv.node_count(),
            resident_slots: self.kv.resident_slot_count(),
            snapshot_bytes: self.kv.snapshot_bytes(),
            ..self.kv_stats
        }
    }

    /// A point-in-time report of the scheduler and its backend.
    pub fn stats(&self) -> SchedulerStats {
        SchedulerStats {
            kv: self.kv_stats(),
            memory: self.backend.memory().unwrap_or_default(),
            queued: self.queue.len(),
            live: self.live_len(),
            adapter: self.active_adapter.clone(),
            row_adapters: {
                let mut names: Vec<String> = self.row_adapters.keys().cloned().collect();
                names.sort_unstable();
                names
            },
            adapter_rows: self.backend.adapter_rows_info().unwrap_or_default(),
        }
    }

    /// Whether the loaded adapter with this name can be selected per decode row.
    pub fn has_row_adapter(&self, name: &str) -> bool {
        self.row_adapters.contains_key(name)
    }

    /// Registers the adapter `name` (a LoRA checkpoint of the backend's base
    /// model). Served per row when the backend can - its requests then share
    /// steps with the others and its prefixes live in their own namespace -
    /// and as a serialized named adapter otherwise (no per-row support, or a
    /// checkpoint the per-row path refuses). Reloading a per-row name gives
    /// it a fresh id: requests already live keep decoding under the old one,
    /// which is freed once they end.
    pub fn load_adapter(&mut self, name: &str, path: &std::path::Path) -> Result<(), InferError> {
        if name.is_empty() {
            return Err(InferError::invalid("an adapter name must not be empty"));
        }
        if self.backend.supports_row_adapters()
            && let Ok(id) = self.backend.load_row_adapter(path, 1.0)
        {
            self.unloaded_adapters.remove(name);
            if let Some(old) = self.row_adapters.insert(name.to_owned(), id) {
                self.retiring.push(old);
                self.release_retired()?;
            }
            return Ok(());
        }
        self.backend.load_adapter(name, path)?;
        self.unloaded_adapters.remove(name);
        // A replacement can fall back from per-row to serialized serving.
        // Stop resolving new requests to the superseded row adapter.
        if let Some(old) = self.row_adapters.remove(name) {
            self.retiring.push(old);
            self.release_retired()?;
        }
        Ok(())
    }

    /// Unloads the per-row adapter `name`. Queued requests naming it are
    /// refused at admission (the name no longer resolves); live ones run to
    /// completion under it, and its KV and prefixes are freed after them.
    pub fn unload_adapter(&mut self, name: &str) -> Result<(), InferError> {
        let id = self.row_adapters.remove(name).ok_or_else(|| {
            InferError::invalid(format!("no per-row adapter is loaded under '{name}'"))
        })?;
        self.unloaded_adapters.insert(name.to_owned());
        self.retiring.push(id);
        self.release_retired()
    }

    /// Frees the retiring per-row adapters no live group decodes under:
    /// their prefix namespace (and its dormant slots), then the adapter.
    pub(crate) fn release_retired(&mut self) -> Result<(), InferError> {
        let mut index = 0;
        while index < self.retiring.len() {
            let id = self.retiring[index];
            let adapter = RowAdapter::Loaded(id);
            if self.live.iter().any(|group| group.adapter == adapter) {
                index += 1;
                continue;
            }
            for slot in self.kv.drop_namespace(namespace(adapter)) {
                self.backend.seq_rm(slot, -1, -1)?;
            }
            self.backend.unload_row_adapter(id)?;
            self.retiring.swap_remove(index);
        }
        Ok(())
    }

    /// How a request's adapter decodes: per row when its name is a per-row
    /// adapter, under the context's adapter set otherwise.
    pub(crate) fn row_adapter(&self, request: &Request) -> RowAdapter {
        request
            .adapter
            .as_ref()
            .and_then(|name| self.row_adapters.get(name))
            .map_or(RowAdapter::Context, |&id| RowAdapter::Loaded(id))
    }

    /// The serialized adapter a request needs active on the backend: its
    /// named adapter, or `None` for the base model and every per-row adapter.
    pub(crate) fn serial_adapter<'r>(&self, request: &'r Request) -> Option<&'r str> {
        request
            .adapter
            .as_deref()
            .filter(|&name| !self.has_row_adapter(name))
    }

    /// Makes `wanted` the backend's active adapter when it is not already:
    /// activation invalidates the resident KV on the backend side (weights
    /// version bump), and the next [`Scheduler::refresh_key`] drops the prefix
    /// tree, so no prefix computed under another adapter is ever reused.
    pub(crate) fn ensure_adapter(&mut self, wanted: Option<&str>) -> Result<(), InferError> {
        let current = self.backend.active_adapter()?;
        if current.as_deref() != wanted {
            self.backend.activate_adapter(wanted)?;
            self.active_adapter = wanted.map(str::to_owned);
            self.refresh_key()?;
        }
        Ok(())
    }

    /// Pins the tree node at exactly `prefix` (which must be resident) so LRU
    /// eviction never releases it - the anchor a multi-turn conversation
    /// keeps its KV through.
    pub fn pin_prefix(&mut self, prefix: &[i32]) -> Result<PinId, InferError> {
        self.refresh_key()?;
        self.kv.pin_at(0, prefix).ok_or_else(|| {
            InferError::invalid("no resident prefix node at exactly that token path")
        })
    }

    /// Releases one pin.
    pub fn unpin(&mut self, id: PinId) -> bool {
        self.kv.unpin(id)
    }

    /// Drops the whole prefix tree when the backend's cache key changed (the
    /// weights/adapter generation moved): no prefix computed under other
    /// weights is ever reused.
    pub(crate) fn refresh_key(&mut self) -> Result<(), InferError> {
        let key = self.backend.cache_key()?;
        if self.kv_key != Some(key) {
            let slots = self.kv.clear();
            for slot in slots {
                self.backend.seq_rm(slot, -1, -1)?;
            }
            // Clearing the tree dropped every pin with it.
            self.retained.clear();
            self.kv_key = Some(key);
        }
        Ok(())
    }

    /// Pins `node` under `key`, replacing an earlier retention of the same key
    /// and releasing the oldest ones past the cap.
    pub(crate) fn retain(&mut self, key: String, node: usize) {
        if let Some(old) = self.retained.remove(&key) {
            self.kv.unpin(old.pin);
        }
        let cap = self.options.max_retained.min(self.n_slots / 4);
        if cap == 0 {
            return;
        }
        while self.retained.len() >= cap && self.release_oldest_retained() {}
        let pin = self.kv.pin_node(node);
        self.retained.insert(
            key,
            Retained {
                pin,
                since: Instant::now(),
            },
        );
    }

    /// Releases the retention named `key`; false when there is none.
    pub(crate) fn release_retained(&mut self, key: &str) -> bool {
        match self.retained.remove(key) {
            Some(retained) => self.kv.unpin(retained.pin),
            None => false,
        }
    }

    /// Releases the oldest retention; false when there is none.
    pub(crate) fn release_oldest_retained(&mut self) -> bool {
        let oldest = self
            .retained
            .iter()
            .min_by_key(|(_, retained)| retained.since)
            .map(|(key, _)| key.clone());
        oldest.is_some_and(|key| self.release_retained(&key))
    }

    /// Releases the retentions older than the TTL.
    pub(crate) fn release_expired_retained(&mut self) {
        let ttl = self.options.retain_ttl;
        let kv = &mut self.kv;
        self.retained.retain(|_, retained| {
            let alive = retained.since.elapsed() < ttl;
            if !alive {
                kv.unpin(retained.pin);
            }
            alive
        });
    }

    /// The backend, for the caller that owns the scheduler's thread (prompt
    /// rendering, adapter registration).
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Mutable access to the backend, same thread only.
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// One-time pool setup: reads the pool geometry and clears every slot,
    /// so residue left by earlier batched generation calls cannot eat the
    /// budget. Both the actor loop and the synchronous driver (see
    /// [`Scheduler::submit`]) call this once before their first step.
    pub fn initialize(&mut self) -> Result<(), InferError> {
        // The scheduler owns placement: start from empty slots.
        let memory = self.backend.memory()?;
        if memory.n_slots > i32::MAX as u32 {
            return Err(InferError::Overflow(
                "backend slot count exceeds signed native IDs".into(),
            ));
        }
        self.n_slots = memory.n_slots as usize;
        for slot in 0..self.n_slots {
            self.backend.seq_rm(slot as i32, -1, -1)?;
        }
        self.active_adapter = self.backend.active_adapter()?;
        Ok(())
    }
}
