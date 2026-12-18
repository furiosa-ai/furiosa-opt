//! The compiler image: device code, memory bindings and profile metadata, stored as a standard
//! little-endian ELF64 relocatable object (`ET_REL`, `EM_NONE`, target arch in `e_flags`).
//!
//! - The outer ELF64 is host-only; the PE ARM firmware reads only `.furiosa.exec` (`FOE1`) staged
//!   into HBM.
//! - Sections with `SHF_ALLOC` are required (`.furiosa.exec`, `.furiosa.contract`,
//!   `.furiosa.weight` / `.furiosa.weight.shared`); unknown `SHF_ALLOC` sections are refused, and
//!   non-`SHF_ALLOC` sections (`.furiosa.profile`, `.comment`, or frontend sections attached via
//!   `objcopy`) are optional.
//! - [`Level`] and [`MARKER_IDS`] are the profile contract with the compiler's device code.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::ops::Deref;

use object::elf::{self, EM_NONE, ET_REL, FileFlags, SHF_ALLOC, SHF_EXECINSTR, SHT_PROGBITS, SectionFlags};
use object::read::elf::{ElfFile64, FileHeader as _, SectionHeader as _};
use object::{Endianness, LittleEndian, Object as _, ObjectSection as _, write};
use serde::{Deserialize, Serialize};

use crate::arch::rngd::{self, sram};
use crate::executable::Executable;
use crate::{Topology, memory};

const ARCH_RNGD: u32 = 2;
const ALIGNMENT: u64 = 64;
const EXEC: &str = ".furiosa.exec";
const CONTRACT: &str = ".furiosa.contract";
const WEIGHT: &str = ".furiosa.weight";
const WEIGHT_SHARED: &str = ".furiosa.weight.shared";
const PROFILE: &str = ".furiosa.profile";

/// A compiler image whose contents passed every rule a load relies on. It is read through
/// [`Parts`] and made only from parts that pass, so no other image exists.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image<'a>(Parts<'a>);

impl<'a> Image<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, String> {
        let file = ElfFile64::<LittleEndian>::parse(bytes).map_err(|e| format!("invalid ELF image: {e}"))?;
        let header = file.elf_header();
        if header.e_type(LittleEndian) != ET_REL || header.e_machine(LittleEndian) != EM_NONE {
            return Err("unsupported ELF image type or machine".into());
        }
        if header.e_flags(LittleEndian).0 != ARCH_RNGD {
            return Err(format!(
                "unsupported image architecture {}",
                header.e_flags(LittleEndian).0
            ));
        }

        let (mut executable, mut contract, mut weight, mut profile) = (None, None, None, None);
        for section in file.sections() {
            let shdr = section.elf_section_header();
            let name = section.name().map_err(|_| "invalid ELF section name")?;
            let is_alloc = (shdr.sh_flags(LittleEndian) & SHF_ALLOC) != SectionFlags(0);
            let data = || section.data().map_err(|e| format!("reading section `{name}`: {e}"));
            let aligned = || {
                shdr.sh_offset(LittleEndian)
                    .is_multiple_of(ALIGNMENT)
                    .then_some(())
                    .ok_or_else(|| format!("section `{name}` is not 64-byte aligned"))
            };
            match name {
                EXEC => {
                    aligned()?;
                    let parsed = Executable::parse(data()?).map_err(|_| "invalid executable section")?;
                    if executable.replace(parsed).is_some() {
                        return Err(format!("duplicate section `{name}`"));
                    }
                }
                CONTRACT => {
                    let parsed: Contract =
                        serde_json::from_slice(data()?).map_err(|e| format!("invalid CONTRACT section: {e}"))?;
                    if contract.replace(parsed).is_some() {
                        return Err(format!("duplicate section `{name}`"));
                    }
                }
                WEIGHT | WEIGHT_SHARED => {
                    aligned()?;
                    let kind = if name == WEIGHT {
                        DramKind::Dram
                    } else {
                        DramKind::DramShared
                    };
                    if weight.replace(Weight { kind, bytes: data()? }).is_some() {
                        return Err("duplicate weight section".into());
                    }
                }
                PROFILE => {
                    let parsed: Profile =
                        serde_json::from_slice(data()?).map_err(|e| format!("invalid PROFILE section: {e}"))?;
                    if profile.replace(parsed).is_some() {
                        return Err(format!("duplicate section `{name}`"));
                    }
                }
                _ if !is_alloc => {}
                _ => return Err(format!("unsupported required section `{name}`")),
            }
        }

        let executable = executable.ok_or("missing EXEC section")?;
        let contract = contract.ok_or("missing CONTRACT section")?;
        Parts {
            topology: contract.topology,
            executable,
            weight,
            stacks: contract.stacks,
            slots: contract.slots,
            inputs: contract.inputs,
            outputs: contract.outputs,
            profile: profile.unwrap_or_default(),
            sram_end: contract.sram_end,
        }
        .try_into()
    }

    pub fn encode(&self) -> Result<Vec<u8>, String> {
        let parts = &self.0;
        let contract = serde_json::to_vec(&Contract {
            topology: parts.topology,
            sram_end: parts.sram_end,
            stacks: parts.stacks,
            slots: parts.slots.clone(),
            inputs: parts.inputs.clone(),
            outputs: parts.outputs.clone(),
        })
        .map_err(|e| e.to_string())?;
        let profile = (!(parts.profile.depth == [0; 3] && parts.profile.spans.is_empty()))
            .then(|| serde_json::to_vec(&parts.profile))
            .transpose()
            .map_err(|e| e.to_string())?;

        let mut sections: Vec<(&str, SectionFlags, u64, &[u8])> = Vec::with_capacity(4);
        sections.push((EXEC, SHF_ALLOC | SHF_EXECINSTR, ALIGNMENT, parts.executable.bytes()));
        sections.push((CONTRACT, SHF_ALLOC, 1, &contract));
        if let Some(weight) = parts.weight {
            let name = match weight.kind {
                DramKind::Dram => WEIGHT,
                DramKind::DramShared => WEIGHT_SHARED,
            };
            sections.push((name, SHF_ALLOC, ALIGNMENT, weight.bytes));
        }
        if let Some(profile) = profile.as_deref() {
            sections.push((PROFILE, SectionFlags(0), 1, profile));
        }

        let mut out = Vec::new();
        let mut writer = write::elf::Writer::new(Endianness::Little, true, &mut out);
        writer.reserve_file_header();
        writer.reserve_null_section_index();
        let mut reserved = Vec::with_capacity(sections.len());
        for &(name, flags, align, payload) in &sections {
            let name_id = writer.add_section_name(name.as_bytes());
            writer.reserve_section_index();
            let offset = writer.reserve(payload.len() as u64, align);
            reserved.push((name_id, flags, align, offset, payload));
        }
        writer.reserve_shstrtab_section_index();
        writer.reserve_shstrtab().map_err(|e| e.to_string())?;
        writer.reserve_section_headers();

        writer
            .write_file_header(&write::elf::FileHeader {
                os_abi: elf::ELFOSABI_NONE,
                abi_version: 0,
                e_type: ET_REL,
                e_machine: EM_NONE,
                e_entry: 0,
                e_flags: FileFlags(ARCH_RNGD),
            })
            .map_err(|e| e.to_string())?;
        for &(_, _, align, _, payload) in &reserved {
            writer.write_align(align);
            writer.write(payload);
        }
        writer.write_shstrtab();
        writer.write_null_section_header();
        for &(name_id, sh_flags, sh_addralign, sh_offset, payload) in &reserved {
            let sh_name = writer.section_name_offset(Some(name_id));
            writer.write_section_header(&write::elf::SectionHeader {
                sh_name,
                sh_type: SHT_PROGBITS,
                sh_flags,
                sh_addr: 0,
                sh_offset,
                sh_size: payload.len() as u64,
                sh_link: 0,
                sh_info: 0,
                sh_addralign,
                sh_entsize: 0,
            });
        }
        writer.write_shstrtab_section_header();
        Ok(out)
    }

    pub fn into_parts(self) -> Parts<'a> {
        self.0
    }
}

impl<'a> TryFrom<Parts<'a>> for Image<'a> {
    type Error = String;

    fn try_from(parts: Parts<'a>) -> Result<Self, String> {
        let Topology { chips, pes } = parts.topology;
        if !(1..=rngd::MAX_CHIPS).contains(&chips) || !(1..=rngd::PES).contains(&pes) {
            return Err(format!("topology {chips}x{pes} is not an RNGD device"));
        }
        let columns = parts.topology.clusters();
        if parts.executable.clusters() != columns {
            return Err("executable columns do not match the topology".into());
        }
        if parts
            .weight
            .is_some_and(|w| w.bytes.is_empty() || !w.bytes.len().is_multiple_of(usize::from(chips)))
        {
            return Err("initial data is empty or not divisible by chip count".into());
        }
        if parts.sram_end > sram::WINDOW.end {
            return Err("temporaries exceed SRAM capacity".into());
        }
        let named = |slot| parts.inputs.contains(&slot) || parts.outputs.contains(&slot);
        if parts
            .inputs
            .iter()
            .chain(&parts.outputs)
            .any(|&slot| slot as usize >= parts.slots.len())
            || !(0..parts.slots.len() as u32).all(named)
        {
            return Err("argument slots do not match the signature".into());
        }
        if parts.profile.spans.iter().any(|span| {
            span.chunk as usize >= parts.executable.chunks()
                || span.cluster as usize >= columns
                || span.begin >= MARKER_IDS
                || span.end >= MARKER_IDS
        }) {
            return Err("profile span names an invalid marker".into());
        }
        Ok(Self(parts))
    }
}

impl<'a> Deref for Image<'a> {
    type Target = Parts<'a>;

    fn deref(&self) -> &Parts<'a> {
        &self.0
    }
}

/// An image's contents before their rules are checked; an [`Image`] holds only contents that pass.
///
/// Device code reads its operands from a table in a fixed order, the compiler's `enum dram_kind`:
/// the weight, a reserved operand, the two stacks (local, then inter-chip; an empty stack has no
/// buffer), then `slots` in signature order. A launch binds `inputs` first, then the `outputs` not
/// already among them; outputs are memory the caller provides.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Parts<'a> {
    pub topology: Topology,
    pub executable: Executable<'a>,
    pub weight: Option<Weight<'a>>,
    pub stacks: [Stack; 2],
    pub slots: Vec<Slot>,
    pub inputs: Vec<u32>,
    pub outputs: Vec<u32>,
    pub profile: Profile,
    pub sram_end: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Weight<'a> {
    pub kind: DramKind,
    /// Every chip's shard in chip order; never empty.
    pub bytes: &'a [u8],
}

/// The DRAM a compiler static lives in: statics never live in SRAM.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum DramKind {
    Dram,
    DramShared,
}

impl From<DramKind> for memory::Kind {
    fn from(kind: DramKind) -> Self {
        match kind {
            DramKind::Dram => Self::Dram,
            DramKind::DramShared => Self::DramShared,
        }
    }
}

/// One of the compiler's stacks.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stack {
    pub kind: DramKind,
    pub size: u64,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot {
    pub kind: memory::Kind,
    pub size: u64,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct Profile {
    /// The most hits one chunk records at each of [`Level::ALL`].
    pub depth: [u32; 3],
    pub spans: Vec<Span>,
}

impl Profile {
    /// The most hits one chunk records at `level`.
    pub fn depth(&self, level: Level) -> u32 {
        self.depth[level as usize - Level::Info as usize]
    }
}

/// Profile levels retain the compiler's `ProfileLevel` and libpe's `tuc_profile_level` values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Info = 3,
    Debug = 4,
    Trace = 5,
}

impl Level {
    pub const ALL: [Self; 3] = [Self::Info, Self::Debug, Self::Trace];
}

/// A span the device brackets with two markers, in one chunk of one cluster column.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub chunk: u32,
    pub cluster: u32,
    pub begin: u16,
    pub end: u16,
    pub upper_bound: bool,
    pub name: String,
    pub instruction: Option<String>,
}

/// Marker ids a profile hit can carry, its low 14 bits.
pub const MARKER_IDS: u16 = 1 << 14;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Contract {
    topology: Topology,
    sram_end: u64,
    stacks: [Stack; 2],
    slots: Vec<Slot>,
    inputs: Vec<u32>,
    outputs: Vec<u32>,
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    fn parts() -> Parts<'static> {
        let executable = Executable::encode(&[vec![b"code"; 4]]).unwrap().leak();
        Parts {
            topology: Topology { chips: 2, pes: 8 },
            executable: Executable::parse(executable).unwrap(),
            weight: Some(Weight {
                kind: DramKind::DramShared,
                bytes: b"weights!",
            }),
            stacks: [
                Stack {
                    kind: DramKind::Dram,
                    size: 128,
                },
                Stack {
                    kind: DramKind::DramShared,
                    size: 256,
                },
            ],
            slots: vec![
                Slot {
                    kind: memory::Kind::Dram,
                    size: 128,
                },
                Slot {
                    kind: memory::Kind::DramShared,
                    size: 64,
                },
                Slot {
                    kind: memory::Kind::Sram,
                    size: 256,
                },
            ],
            inputs: vec![0, 1],
            outputs: vec![0, 2],
            profile: Profile {
                depth: [2, 3, 4],
                spans: vec![Span {
                    chunk: 0,
                    cluster: 3,
                    name: "task".into(),
                    begin: 1,
                    end: 2,
                    instruction: Some("7".into()),
                    upper_bound: true,
                }],
            },
            sram_end: 1024,
        }
    }

    fn elf_with_extra(image: &Image<'_>, extra_name: &str, extra_flags: SectionFlags, extra: &[u8]) -> Vec<u8> {
        let base = image.encode().unwrap();
        let file = ElfFile64::<LittleEndian>::parse(&base).unwrap();
        let mut out = Vec::new();
        let mut writer = write::elf::Writer::new(Endianness::Little, true, &mut out);
        writer.reserve_file_header();
        writer.reserve_null_section_index();
        let mut sections = Vec::new();
        for s in file.sections() {
            let shdr = s.elf_section_header();
            let name = s.name().unwrap();
            if name.is_empty() || name == ".shstrtab" {
                continue;
            }
            let data = s.data().unwrap();
            let align = shdr.sh_addralign(LittleEndian).max(1);
            let id = writer.add_section_name(name.as_bytes());
            writer.reserve_section_index();
            let offset = writer.reserve(data.len() as u64, align);
            sections.push((id, shdr.sh_flags(LittleEndian), align, offset, data));
        }
        let id = writer.add_section_name(extra_name.as_bytes());
        writer.reserve_section_index();
        let offset = writer.reserve(extra.len() as u64, 1);
        sections.push((id, extra_flags, 1, offset, extra));
        writer.reserve_shstrtab_section_index();
        writer.reserve_shstrtab().unwrap();
        writer.reserve_section_headers();
        writer
            .write_file_header(&write::elf::FileHeader {
                os_abi: elf::ELFOSABI_NONE,
                abi_version: 0,
                e_type: ET_REL,
                e_machine: EM_NONE,
                e_entry: 0,
                e_flags: FileFlags(ARCH_RNGD),
            })
            .unwrap();
        for &(_, _, align, _, data) in &sections {
            writer.write_align(align);
            writer.write(data);
        }
        writer.write_shstrtab();
        writer.write_null_section_header();
        for &(id, sh_flags, sh_addralign, sh_offset, data) in &sections {
            let sh_name = writer.section_name_offset(Some(id));
            writer.write_section_header(&write::elf::SectionHeader {
                sh_name,
                sh_type: SHT_PROGBITS,
                sh_flags,
                sh_addr: 0,
                sh_offset,
                sh_size: data.len() as u64,
                sh_link: 0,
                sh_info: 0,
                sh_addralign,
                sh_entsize: 0,
            });
        }
        writer.write_shstrtab_section_header();
        out
    }

    /// Encoded images are valid ELF64 relocatable objects that round-trip zero-copy on 64-byte
    /// boundaries and reject truncated prefixes or unsupported architectures.
    #[test]
    fn round_trips_zero_copy_and_rejects_truncation() {
        let image = Image::try_from(parts()).unwrap();
        let bytes = image.encode().unwrap();
        assert_eq!(&bytes[..4], b"\x7fELF");
        let decoded = Image::parse(&bytes).unwrap();
        assert_eq!(decoded, image);

        let range = bytes.as_ptr_range();
        let base = bytes.as_ptr() as usize;
        for ptr in [
            decoded.executable.bytes().as_ptr(),
            decoded.weight.unwrap().bytes.as_ptr(),
        ] {
            assert!(range.contains(&ptr));
            assert_eq!((ptr as usize - base) % ALIGNMENT as usize, 0);
        }

        for len in 0..bytes.len() {
            assert!(Image::parse(&bytes[..len]).is_err(), "{len} bytes");
        }
        let mut bad_arch = bytes.clone();
        bad_arch[48..52].copy_from_slice(&3u32.to_le_bytes());
        assert!(Image::parse(&bad_arch).unwrap_err().contains("architecture"));
    }

    /// Unknown `SHF_ALLOC` sections and unknown `Contract` fields are refused while unknown
    /// non-`SHF_ALLOC` sections are skipped.
    #[test]
    fn enforces_required_and_optional_sections() {
        let image = Image::try_from(parts()).unwrap();
        let with_optional = elf_with_extra(&image, ".furiosa.torch", SectionFlags(0), br#"{"shape":[1,64]}"#);
        assert_eq!(Image::parse(&with_optional).unwrap(), image);

        let with_required = elf_with_extra(&image, ".furiosa.future", SHF_ALLOC, b"req");
        assert!(Image::parse(&with_required).unwrap_err().contains("required"));

        let bad_contract = serde_json::from_slice::<Contract>(
            br#"{"topology":{"chips":1,"pes":8},"sram_end":0,"stacks":[{"kind":"Dram","size":0},{"kind":"Dram","size":0}],"slots":[],"inputs":[],"outputs":[],"future":true}"#,
        );
        assert!(bad_contract.is_err());
    }

    /// Invalid topologies, slot coverage mismatches, profile markers, and bad weights are refused.
    #[test]
    fn rejects_invalid_invariants() {
        let refused = |edit: fn(&mut Parts<'static>)| {
            let mut p = parts();
            edit(&mut p);
            Image::try_from(p).err()
        };
        assert!(refused(|p| p.topology.chips = 0).is_some());
        assert!(
            refused(|p| p.slots.push(Slot {
                kind: memory::Kind::Dram,
                size: 8
            }))
            .is_some()
        );
        assert!(refused(|p| p.inputs.push(3)).is_some());
        assert!(refused(|p| p.sram_end = sram::WINDOW.end + 1).is_some());
        assert!(refused(|p| p.profile.spans[0].end = MARKER_IDS).is_some());
        assert!(
            refused(|p| p.weight = Some(Weight {
                kind: DramKind::Dram,
                bytes: b"odd"
            }))
            .is_some()
        );
    }
}
