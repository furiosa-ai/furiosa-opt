//! Executes a standalone compiled Furiosa Opt ELF64 image on Furiosa NPUs.
//!
//! Takes one raw-byte file per input (`-i`/`--in`) and one per output (`-o`/`--out`), in launch
//! binding order (`inputs`, then `outputs` not already among `inputs`). Multi-chip parameters use
//! one contiguous file of `size_per_chip * chips` bytes in chip rank order. Can be registered as a
//! `binfmt_misc` interpreter so `./kernel.elf -i ... -o ...` runs directly.

use std::path::PathBuf;
use std::sync::Arc;

use clap::Parser;
use furiosa_opt_rt::memory::Kind;
use furiosa_opt_rt::{Argument, Device, Error, Image, Placement, registry};

#[derive(Debug, Parser)]
#[command(name = "furiosa-opt-rt", version)]
struct Cli {
    /// Physical chip indices the device may be chosen from, comma-separated.
    #[arg(long, value_delimiter = ',')]
    chips: Option<Vec<u8>>,
    /// Path to the compiled ELF64 image file.
    #[arg(value_name = "IMAGE")]
    image: PathBuf,
    /// Input raw-byte files (`in`/`inout` slots, read-only), in signature order.
    #[arg(short = 'i', long = "in", value_name = "FILE")]
    inputs: Vec<PathBuf>,
    /// Output raw-byte files (`inout`/`out` slots), in signature order.
    #[arg(short = 'o', long = "out", value_name = "FILE")]
    outputs: Vec<PathBuf>,
}

async fn run(args: Cli) -> Result<(), Box<dyn std::error::Error>> {
    let bytes = std::fs::read(&args.image).map_err(|e| format!("{}: {e}", args.image.display()))?;
    let image = Image::parse(&bytes).map_err(Error::Invalid)?;
    let order: Vec<u32> = image
        .inputs
        .iter()
        .copied()
        .chain(image.outputs.iter().copied().filter(|s| !image.inputs.contains(s)))
        .collect();
    if let Some(&slot) = order.iter().find(|&&s| image.slots[s as usize].kind == Kind::Sram) {
        return Err(format!("slot {slot} resides in Sram and cannot be transferred via host files").into());
    }
    if args.inputs.len() != image.inputs.len() {
        return Err(format!(
            "image takes {} `-i`/`--in` file(s), got {}",
            image.inputs.len(),
            args.inputs.len()
        )
        .into());
    }
    if args.outputs.len() != image.outputs.len() {
        return Err(format!(
            "image takes {} `-o`/`--out` file(s), got {}",
            image.outputs.len(),
            args.outputs.len()
        )
        .into());
    }

    let chips = usize::from(image.topology.chips);
    let mut in_paths = args.inputs.iter();
    let mut out_paths = args.outputs.iter();
    let mut host_inputs = Vec::with_capacity(order.len());
    let mut host_outputs = Vec::with_capacity(args.outputs.len());
    for (index, &slot) in order.iter().enumerate() {
        let size = usize::try_from(image.slots[slot as usize].size)?;
        let total = size.checked_mul(chips).ok_or("parameter byte size overflows usize")?;
        host_inputs.push(if image.inputs.contains(&slot) {
            let path = in_paths.next().expect("checked");
            let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            if data.len() != total {
                return Err(format!("{}: got {} bytes, expected {total}", path.display(), data.len()).into());
            }
            Some(data)
        } else {
            None
        });
        if image.outputs.contains(&slot) {
            host_outputs.push((index, out_paths.next().expect("checked").clone(), vec![0u8; total]));
        }
    }

    let device = match args.chips {
        Some(chips) => {
            let placements = Placement::place(image.topology, chips);
            if placements.is_empty() {
                return Err(format!(
                    "--chips does not provide enough chips for topology {}x{}",
                    image.topology.chips, image.topology.pes
                )
                .into());
            }
            Arc::new(Device::new(placements.as_slice())?)
        }
        None => Arc::new(Device::new(image.topology)?),
    };
    let slots: Vec<_> = order
        .iter()
        .map(|&s| (image.slots[s as usize], image.outputs.contains(&s)))
        .collect();
    let name = args
        .image
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    // SAFETY: the caller supplies a trusted image from the matching compiler.
    let function = unsafe { registry::load(&bytes, name, &device, None) }.await?;
    drop(bytes);

    let mut buffers = slots
        .iter()
        .map(|(slot, _)| device.alloc(slot.kind, slot.size as usize))
        .collect::<furiosa_opt_rt::Result<Vec<_>>>()?;

    {
        let mut writes = Vec::new();
        for (data, buffer) in host_inputs.iter().zip(&mut buffers) {
            if let Some(data) = data {
                writes.push((data.as_slice().into(), buffer.slice_mut(..)?));
            }
        }
        if !writes.is_empty() {
            device.write(writes).await?;
        }
    }

    let arguments = slots
        .iter()
        .zip(&buffers)
        .map(|((_, is_out), buffer)| {
            if *is_out {
                Ok(Argument::Write(buffer.slice(..)?))
            } else {
                Ok(Argument::Read(buffer.slice(..)?))
            }
        })
        .collect::<furiosa_opt_rt::Result<Vec<_>>>()?;
    function.launch(arguments)?.await?;

    if !host_outputs.is_empty() {
        let mut reads = Vec::with_capacity(host_outputs.len());
        for (index, _, data) in &mut host_outputs {
            reads.push((buffers[*index].slice(..)?, data.as_mut_slice().into()));
        }
        device.read(reads).await?;
        for (_, path, data) in host_outputs {
            std::fs::write(&path, &data).map_err(|e| format!("{}: {e}", path.display()))?;
        }
    }
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // `RUST_LOG=furiosa_opt_firmware=debug` sets what the clusters log.
    env_logger::init();
    run(Cli::parse()).await
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    /// CLI parses `--chips`, `<IMAGE>`, `-i`/`--in`, and `-o`/`--out` directly (usable via `binfmt_misc`).
    #[test]
    fn cli_parses_image_and_io_flags() {
        let args = Cli::try_parse_from([
            "furiosa-opt-rt",
            "--chips",
            "2,3",
            "kernel.elf",
            "-i",
            "a.bin",
            "--in",
            "b.bin",
            "-o",
            "c.bin",
            "--out",
            "d.bin",
        ])
        .unwrap();
        assert_eq!(args.chips, Some(vec![2, 3]));
        assert_eq!(args.image, Path::new("kernel.elf"));
        assert_eq!(args.inputs, ["a.bin", "b.bin"].map(PathBuf::from));
        assert_eq!(args.outputs, ["c.bin", "d.bin"].map(PathBuf::from));
    }
}
