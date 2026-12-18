//! Experimental copies of large, shader-read-only shared inputs on discrete GPUs.
//! The default path records nothing. A trace logs only layout metadata. Enabling a copy
//! requires the digest of a previously observed shader module and one explicit buffer slot.
use super::{Access, Accesses, Building, Core, Descriptor, Error, FieldValue, Kernel, Slot};
use crate::buffer::BufferObject;
use crate::counters::Site;
use crate::memory::{Block, MemoryClass};
use crate::record::Reach;
use ash::vk;
use std::collections::HashSet;
use std::sync::{Arc, Mutex, OnceLock, Weak};

const MIN_BYTES: u64 = 1 << 20;
const MAX_BYTES: u64 = 16 << 20;

struct Options {
    trace: bool,
    binding: Option<(String, u32)>,
}

fn options() -> &'static Options {
    static CONFIG: OnceLock<Options> = OnceLock::new();
    CONFIG.get_or_init(|| Options {
        trace: std::env::var("M2V_STAGE_READ_TRACE").as_deref() == Ok("1"),
        binding: std::env::var("M2V_STAGE_READ").ok().and_then(|s| {
            let (digest, slot) = s.split_once(':')?;
            let index = slot.parse::<u32>().ok()?;
            (digest.len() == 64
                && digest.bytes().all(|c| c.is_ascii_hexdigit())
                && index < super::BUFFER_SLOTS)
                .then(|| (digest.to_ascii_lowercase(), index))
        }),
    })
}

pub(super) fn enabled() -> bool {
    let opt = options();
    opt.trace || opt.binding.is_some()
}

/// Give each recording its own temporary storage. A completion can notify the guest
/// before the reaper releases the command's last reference. A single global slot
/// therefore makes the next submission read system RAM even for sequential callers.
/// Four independent slots accommodate that lag without sharing writable GPU memory.
/// At most 4 × 16 MiB of payload can be live. Weak handles retain no device allocation.
/// Fall back to the original descriptors under pressure, on lock contention or when
/// a larger input would require a second allocation in this recording.
fn scratch(building: &mut Building, core: &Arc<Core>, len: u64) -> Option<Arc<Block>> {
    if let Some(block) = &building.read_scratch {
        return (block.memory.len >= len).then(|| Arc::clone(block));
    }
    static ACTIVE: Mutex<[Weak<Block>; 4]> = Mutex::new([const { Weak::new() }; 4]);
    let mut active = ACTIVE.try_lock().ok()?;
    // Only replace dead handles. A live handle may still be used by a different queue.
    let free = active.iter_mut().find(|block| block.strong_count() == 0)?;
    let memory = core
        .take_memory(MemoryClass::Private, len, Site::StagingRegion)
        .ok()?;
    let block = Arc::new(Block::new(memory, Arc::clone(core)));
    if block.memory.spilled() {
        return None;
    }
    *free = Arc::downgrade(&block);
    drop(active);
    building.keep_block(&block);
    building.read_scratch = Some(Arc::clone(&block));
    Some(block)
}

/// Called after normal shader hazard tracking and before recording a direct dispatch.
/// Keeping the CPU-visible buffer as the source preserves updates made after an earlier
/// submission. Every dispatch takes a fresh copy, including a repeat in the same encoder.
pub(super) fn prepare(
    building: &mut Building,
    core: &Arc<Core>,
    kernel: &Kernel,
    accesses: &Accesses<'_>,
) -> Result<Option<(usize, Descriptor)>, Error> {
    let interface = &kernel.interface;
    let opt = options();
    if !interface.buffers.iter().any(|&(i, _)| {
        matches!(accesses.slots.get(i as usize),
        Some(Slot::Buffer{buffer, ..}) if buffer.is_shared() && buffer.length() >= MIN_BYTES)
    }) {
        return Ok(None);
    }
    let digest = kernel.staging_digest();
    if opt.trace {
        static SEEN: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
        if let Ok(mut seen) = SEEN.get_or_init(Default::default).try_lock() {
            if seen.len() < 128 && seen.insert(digest.to_owned()) {
                eprintln!(
                    "m2v-read-layout hash={digest} unified={} textures={} requested={:?}",
                    building.device.has_unified_memory(),
                    interface.textures.len(),
                    opt.binding
                );
                for &(i, access) in &interface.buffers {
                    if let Some(Slot::Buffer { buffer, offset, .. }) =
                        accesses.slots.get(i as usize)
                    {
                        eprintln!("m2v-read-map hash={digest} slot={i} access={access:?} shared={} bytes={} offset={} descriptor={} unbound={} declared={}",
                            buffer.is_shared(), buffer.length(), offset, interface.views.iter().any(|&(slot, _)| slot == i),
                            interface.reads_unbound || interface.writes_unbound, accesses.declared.len());
                        let span = buffer.span();
                        let pointer = interface.fields.iter().any(
                            |f| matches!(f.value, FieldValue::BufferAddress{slot, ..} if slot==i),
                        );
                        eprintln!("m2v-read-storage slot={i} block={} start={} id={} pool={} import={} pointer={pointer}",
                            span.block.get(), span.start, buffer.id(), buffer.ordinary_pool_buffer(), buffer.staging_host_import());
                    }
                }
            }
        }
    }
    let Some((allowed, slot)) = &opt.binding else {
        return Ok(None);
    };
    if digest != allowed {
        return Ok(None);
    }
    // Keep logs bounded even on a long run, but distinguish layout, alias and allocation failures.
    let skip = |reason: &'static str| {
        static SKIPPED: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
        if opt.trace
            && SKIPPED
                .get_or_init(Default::default)
                .try_lock()
                .is_ok_and(|mut set| set.insert(reason))
        {
            eprintln!("m2v-read-skip slot={slot} reason={reason}");
        }
        Ok(None)
    };
    if building.device.has_unified_memory()
        || interface.reads_unbound
        || interface.writes_unbound
        || !interface.textures.is_empty()
        || !accesses.declared.is_empty()
        || !interface.buffers.contains(&(*slot, Access::Read))
    {
        return skip("interface");
    }
    // A shader seeing the real device pointer could compare or publish it. A storage
    // descriptor with no address field allows substituting storage without changing identity.
    // Only storage descriptors accept the full staged range. Uniform
    // descriptors have independent size and alignment limits.
    if interface
        .views
        .iter()
        .any(|&(i, uniform)| i == *slot && uniform)
    {
        return skip("uniform");
    }
    let Some(index) = interface.views.iter().position(|&(i, _)| i == *slot) else {
        return skip("no-view");
    };
    if interface
        .fields
        .iter()
        .any(|f| matches!(f.value, FieldValue::BufferAddress{slot:i, ..} if i == *slot))
    {
        return skip("pointer");
    }
    let Some(Slot::Buffer {
        buffer, offset: 0, ..
    }) = accesses.slots.get(*slot as usize)
    else {
        return skip("offset");
    };
    let len = buffer.length();
    if !(MIN_BYTES..=MAX_BYTES).contains(&len)
        || !len.is_multiple_of(4)
        || !buffer.is_shared()
        || !(buffer.ordinary_pool_buffer() || buffer.staging_host_import())
    {
        return skip("source");
    }
    let source = buffer.span();
    // A private parameter block cannot alias ordinary Shared storage. For mapped host imports,
    // block identity alone is insufficient. Reject overlapping CPU byte ranges too. Reject
    // external types that cannot be compared with either representation. Disjoint slices
    // of a single slab use the same block ID and retain Metal's original ordering.
    for &(i, _) in &interface.buffers {
        if i == *slot {
            continue;
        }
        if let Some(Slot::Buffer { buffer: other, .. }) = accesses.slots.get(i as usize) {
            let span = other.span();
            if span.block == source.block && span.start < source.end && source.start < span.end {
                return skip("alias");
            }
            if !other.is_shared() {
                continue;
            }
            if !other.ordinary_pool_buffer() && !other.staging_host_import() {
                return skip("peer");
            }
            if buffer.staging_host_import() || other.staging_host_import() {
                let (Some(a), Some(b)) = (buffer.contents(), other.contents()) else {
                    return skip("unmapped");
                };
                let a = a.as_ptr() as usize;
                let b = b.as_ptr() as usize;
                if a < b.saturating_add(other.length() as usize)
                    && b < a.saturating_add(len as usize)
                {
                    return skip("host-alias");
                }
            }
        }
    }
    let (from, at) = buffer.device_range();
    let align = core.ring.align();
    if !at.is_multiple_of(align) {
        return skip("source-align");
    }
    let Some(block) = scratch(building, core, len) else {
        return skip("scratch");
    };
    let (to, dest) = block.memory.range(0);
    if !dest.is_multiple_of(align) {
        return skip("target-align");
    }
    let cmd = building.command(Reach::Commands)?;
    // Order previous GPU writes to the source and reads of reused scratch before copying.
    // Submission orders prior coherent host writes. The second dependency makes all copied
    // bytes visible to the compute shader. Both buffers stay alive until completion.
    let before = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::HOST_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE)];
    let after = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COPY)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_READ)];
    let copy = [vk::BufferCopy::default()
        .src_offset(at)
        .dst_offset(dest)
        .size(len)];
    // SAFETY: both buffers belong to this device. Their ranges were checked, the destination
    // is a separate private block, and this command records outside a render pass.
    unsafe {
        core.device
            .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&before));
        core.device.cmd_copy_buffer(cmd, from, to, &copy);
        core.device
            .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
    }
    if opt.trace {
        static HIT: std::sync::Once = std::sync::Once::new();
        HIT.call_once(|| eprintln!("m2v-read-staged hash={digest} slot={slot} bytes={len}"));
    }
    Ok(Some((index, (to, dest, len, false))))
}
