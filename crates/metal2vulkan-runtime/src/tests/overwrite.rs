//! Exercise both kinds of shared memory with padded rows. Each case ends at command-buffer
//! completion, so changing the host bytes between cases is legal. A skipped write-back,
//! a missed partial read or a copy that touches pitch padding must all be observable.

use crate::tests::command::on_device::each_device;
use crate::tests::draw::on_device::{pass, run};
use crate::tests::import::on_device::{free, host_memory, releasing, wait_until};
use crate::texture::TextureObject;
use crate::{
    BufferLayout, ClearColor, IndexClass, LoadAction, MemoryClass, PixelFormat, StorageMode,
    TextureDescriptor, TexturePlace, TextureType, TextureUsage,
};
use std::sync::atomic::Ordering;
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
enum Operation {
    Clear,
    Upload,
    Blit,
    Load,
    PartialClear,
    PartialUpload,
    PartialBlit,
}

/// Verify the exact bytes independently of the device's in-place/copy choice.
/// Print timings for manual A/B measurements without asserting on clock speed.
#[test]
fn shared_color_overwrites_preserve_texels_and_padding() {
    exercise(true);
}

/// The same operations on runtime-owned Shared pages also exercise the fallback
/// for a device without linear colour attachment support.
#[test]
fn allocated_shared_color_overwrites_preserve_texels_and_padding() {
    exercise(false);
}

fn exercise(imported: bool) {
    let label = if imported {
        "host_overwrite"
    } else {
        "allocated_overwrite"
    };
    each_device(label, |name, _, device| {
        const WIDTH: u32 = 2048;
        const HEIGHT: u32 = 1280;
        const ROW: u64 = WIDTH as u64 * 4;
        const ROUNDS: usize = 36;
        let format = PixelFormat::RGBA8Unorm;
        let stride = device
            .minimum_linear_texture_alignment(format)
            .expect("pitch");
        let pitch = (ROW + 1).next_multiple_of(stride);
        let mut len = pitch * u64::from(HEIGHT);
        let mut held = None;
        let storage = if imported {
            let Some(&(_, alignment)) = device.core().imports.host.as_ref() else {
                println!("{label}: {name}: host imports unavailable");
                return;
            };
            len = len.next_multiple_of(alignment);
            let (pointer, mapping) = host_memory(len, alignment);
            let (release, released) = releasing();
            held = Some((mapping, released));
            // SAFETY: the mapping spans len bytes and survives until release below.
            unsafe { device.import_host_memory(pointer, len, release) }
                .expect("host import")
                .0
        } else {
            device
                .take_block(MemoryClass::Shared, len)
                .expect("shared storage")
        };
        let buffer = device
            .new_buffer(storage.id, 0, len, None)
            .expect("host buffer");
        let pointer = buffer.contents().expect("host mapping");
        let first = IndexClass::Texture.range().start;
        device
            .grant_indices(IndexClass::Texture, first, 1)
            .expect("grant");
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, WIDTH, HEIGHT);
        d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        let target = buffer
            .new_texture(&d, Some(first), 0, pitch)
            .expect("target");
        let reason = target.copied_over().map(|(_, copy)| copy.kind.cause);
        let copied = reason.is_some();
        let eligible = matches!(
            reason,
            Some(crate::OverCause::HostMemory | crate::OverCause::LinearFeatures)
        );
        println!("storage={label} cause={reason:?}");
        let queue = device.new_command_queue(4).expect("queue");
        let counters = device.counters();

        // A private buffer and an ordinary texture provide two independent sources.
        let bytes = ROW * u64::from(HEIGHT);
        let block = device
            .take_block(MemoryClass::Private, bytes)
            .expect("storage");
        let src = device.new_buffer(block.id, 0, bytes, None).expect("source");
        d.storage_mode = StorageMode::Shared;
        let image = device.new_texture_for_views(&d).expect("source image");
        {
            let init = queue.command_buffer().expect("init");
            let mut fill = init.blit_command_encoder().expect("fill");
            fill.fill_buffer(&src, 0..bytes, 0x59).expect("fill source");
            fill.end_encoding();
            let mut clear = pass(&image, None);
            clear.color_attachments[0].clear_color = ClearColor::new(0.0, 0.0, 0.0, 0.0);
            init.render_command_encoder(&clear)
                .expect("initial clear")
                .end_encoding();
            run(name, &init);
        }

        for op in [
            Operation::Clear,
            Operation::Upload,
            Operation::Blit,
            Operation::Load,
            Operation::PartialClear,
            Operation::PartialUpload,
            Operation::PartialBlit,
        ] {
            let (wide, value) = match op {
                Operation::Clear => (WIDTH, 255),
                Operation::Upload => (WIDTH, 0x59),
                Operation::Blit => (WIDTH, 0),
                Operation::Load => (WIDTH, 0x37),
                Operation::PartialClear => (WIDTH / 2, 255),
                Operation::PartialUpload => (WIDTH / 2, 0x59),
                Operation::PartialBlit => (WIDTH / 2, 0),
            };
            let submit = || {
                let cb = queue.command_buffer().expect("commands");
                let size = [wide, HEIGHT, 1];
                let zero = TexturePlace::default();
                match op {
                    Operation::Clear | Operation::PartialClear | Operation::Load => {
                        let mut desc = pass(&target, None);
                        desc.render_target_width = wide;
                        let color = &mut desc.color_attachments[0];
                        color.clear_color = ClearColor::new(1.0, 1.0, 1.0, 1.0);
                        if matches!(op, Operation::Load) {
                            color.load_action = LoadAction::Load;
                        }
                        cb.render_command_encoder(&desc)
                            .expect("pass")
                            .end_encoding();
                    }
                    Operation::Upload | Operation::PartialUpload => {
                        let layout = BufferLayout {
                            offset: 0,
                            bytes_per_row: ROW,
                            bytes_per_image: 0,
                        };
                        let mut enc = cb.blit_command_encoder().expect("upload");
                        enc.copy_from_buffer(&src, layout, size, &target, zero)
                            .expect("buffer copy");
                        enc.end_encoding();
                    }
                    Operation::Blit | Operation::PartialBlit => {
                        let mut enc = cb.blit_command_encoder().expect("blit");
                        enc.copy_from_texture(&image, zero, size, &target, zero)
                            .expect("image copy");
                        enc.end_encoding();
                    }
                }
                run(name, &cb);
            };
            // SAFETY: no submission is pending and the complete mapping remains allocated.
            unsafe { std::ptr::write_bytes(pointer.as_ptr(), 0x37, len as usize) };
            for _ in 0..4 {
                submit();
            }
            let before = counters.metrics();
            let mut times = [0u128; ROUNDS];
            for t in &mut times {
                let start = Instant::now();
                submit();
                *t = start.elapsed().as_nanos();
            }
            let after = counters.metrics();
            let copies = (after.over_copies - before.over_copies) / ROUNDS as u64;
            let traffic = (after.over_copy_bytes - before.over_copy_bytes) / ROUNDS as u64;
            // A copied image must always write back. Exactly one leading
            // upload may disappear, and only for a full replacement. An in-place
            // image never needs either transfer during a submission.
            let expected = if !copied {
                0
            } else if eligible
                && matches!(op, Operation::Clear | Operation::Upload | Operation::Blit)
            {
                1
            } else {
                2
            };
            assert_eq!(
                after.over_copies - before.over_copies,
                expected * ROUNDS as u64,
                "{name}: {op:?} copy count"
            );
            assert_eq!(
                after.over_copy_bytes - before.over_copy_bytes,
                expected * bytes * ROUNDS as u64,
                "{name}: {op:?} byte count"
            );
            times.sort_unstable();
            println!("OVERWRITE {op:?} copied={copied} rounds={ROUNDS} copies={copies} bytes={traffic} median_ns={} p95_ns={}", times[ROUNDS / 2], times[ROUNDS * 95 / 100]);

            // SAFETY: completion made every write visible. Read texels, row padding
            // and the alignment tail, none of which the test touches during submission.
            let data = unsafe { std::slice::from_raw_parts(pointer.as_ptr(), len as usize) };
            let line = wide as usize * 4;
            for row in data[..pitch as usize * HEIGHT as usize].chunks_exact(pitch as usize) {
                assert!(
                    row[..line].iter().all(|&x| x == value),
                    "{name}: {op:?} output"
                );
                assert!(
                    row[line..].iter().all(|&x| x == 0x37),
                    "{name}: {op:?} preserved"
                );
            }
            assert!(data[pitch as usize * HEIGHT as usize..]
                .iter()
                .all(|&x| x == 0x37));
        }
        drop((image, src, block, target, buffer, storage, queue));
        if let Some((mapping, released)) = held {
            wait_until(&device, "host release", || released.load(Ordering::SeqCst));
            free(mapping);
        }
    });
}
