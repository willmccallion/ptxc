//! `Constants`: where each of a program's constants is on the device, in
//! its own blob or in that of a program loaded together with it.

use crate::error::RuntimeError;
use crate::load::{allocation, byte_size};
use ptxc_core::{ByteOffset, ByteSize};
use ptxc_cuda::{Context, DeviceBuffer};
use ptxc_program::{BUFFER_ALIGNMENT, Location, Program};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// Each constant's place on the device, by its offset in the program's blob.
#[derive(Debug)]
pub(crate) struct Constants {
    places: HashMap<ByteOffset, Place>,
    /// The bytes uploaded for this program.
    uploaded: ByteSize,
}

/// An offset in a blob on the device, which lives as long as any program
/// reading it.
#[derive(Clone, Debug)]
pub(crate) struct Place {
    pub(crate) blob: Arc<DeviceBuffer>,
    pub(crate) offset: ByteOffset,
}

impl Constants {
    /// All of `program`'s constants, uploaded.
    pub(crate) fn upload(program: &Program, context: &Context) -> Result<Self, RuntimeError> {
        let blob = blob(program.constants(), context)?;
        let places = contents(program)?
            .into_keys()
            .map(|offset| (offset, Place { blob: Arc::clone(&blob), offset }))
            .collect();
        Ok(Self { places, uploaded: byte_size(program.constants().len())? })
    }

    /// `program`'s constants, each on the device already if one of
    /// `first`'s, placed as `held`, has the same bytes: a model's prompt
    /// and one-token programs so hold its weights once.
    pub(crate) fn share(
        program: &Program,
        (first, held): (&Program, &Self),
        context: &Context,
    ) -> Result<Self, RuntimeError> {
        let Division { shared, own, bytes } = divide(&contents(program)?, &contents(first)?)?;
        let blob = blob(&bytes, context)?;
        let shared =
            shared.into_iter().map(|(offset, theirs)| (offset, held.place(theirs).clone()));
        let own = own
            .into_iter()
            .map(|(offset, packed)| (offset, Place { blob: Arc::clone(&blob), offset: packed }));
        Ok(Self { places: shared.chain(own).collect(), uploaded: byte_size(bytes.len())? })
    }

    /// Where the program's constant at `offset` of its blob is.
    pub(crate) fn place(&self, offset: ByteOffset) -> &Place {
        &self.places[&offset]
    }

    /// The bytes uploaded for this program.
    pub(crate) const fn uploaded(&self) -> ByteSize {
        self.uploaded
    }
}

/// `bytes` on the device.
fn blob(bytes: &[u8], context: &Context) -> Result<Arc<DeviceBuffer>, RuntimeError> {
    let mut blob = allocation(context, byte_size(bytes.len())?)?;
    if !bytes.is_empty() {
        context.stream()?.copy_from_host(bytes, &mut blob)?;
    }
    Ok(Arc::new(blob))
}

/// Each constant's bytes, by its offset in `program`'s blob: the longest
/// one's where several share an offset, as an empty constant, which takes
/// no room, does with the next.
fn contents(program: &Program) -> Result<BTreeMap<ByteOffset, &[u8]>, RuntimeError> {
    let mut sizes: BTreeMap<ByteOffset, ByteSize> = BTreeMap::new();
    for buffer in program.buffers() {
        let Location::Constant(offset) = buffer.location else { continue };
        let size = buffer.elements.in_bytes(buffer.dtype).map_err(|_| RuntimeError::TooLarge)?;
        let longest = sizes.entry(offset).or_insert(size);
        *longest = size.max(*longest);
    }
    let index = |bytes: u64| usize::try_from(bytes).map_err(|_| RuntimeError::TooLarge);
    sizes
        .into_iter()
        .map(|(offset, size)| {
            let start = index(offset.get())?;
            Ok((offset, &program.constants()[start..start + index(size.get())?]))
        })
        .collect()
}

/// Constants divided into those another program holds and the rest.
#[derive(PartialEq, Eq, Debug)]
struct Division {
    /// Each one's offset, and its equal's in the other program's blob.
    shared: Vec<(ByteOffset, ByteOffset)>,
    /// Each other one's offset, and its offset in `bytes`.
    own: Vec<(ByteOffset, ByteOffset)>,
    /// The bytes of those not shared, packed at the alignment of a blob.
    bytes: Vec<u8>,
}

/// `constants` divided by whether one of `held` has the same bytes.
fn divide(
    constants: &BTreeMap<ByteOffset, &[u8]>,
    held: &BTreeMap<ByteOffset, &[u8]>,
) -> Result<Division, RuntimeError> {
    let mut by_length: HashMap<usize, Vec<(ByteOffset, &[u8])>> = HashMap::new();
    for (&offset, &bytes) in held {
        by_length.entry(bytes.len()).or_default().push((offset, bytes));
    }
    let mut division = Division { shared: Vec::new(), own: Vec::new(), bytes: Vec::new() };
    for (&offset, &bytes) in constants {
        let candidates = by_length.get(&bytes.len()).map_or(&[][..], Vec::as_slice);
        if let Some(&(theirs, _)) = candidates.iter().find(|(_, held)| *held == bytes) {
            division.shared.push((offset, theirs));
        } else {
            let packed = append_aligned(&mut division.bytes, bytes)?;
            division.own.push((offset, packed));
        }
    }
    Ok(division)
}

/// Appends `bytes` to `blob` at the next aligned offset, which it returns.
fn append_aligned(blob: &mut Vec<u8>, bytes: &[u8]) -> Result<ByteOffset, RuntimeError> {
    let length = u64::try_from(blob.len()).map_err(|_| RuntimeError::TooLarge)?;
    let offset =
        ByteOffset::new(length).align_up(BUFFER_ALIGNMENT).map_err(|_| RuntimeError::TooLarge)?;
    blob.resize(usize::try_from(offset.get()).map_err(|_| RuntimeError::TooLarge)?, 0);
    blob.extend_from_slice(bytes);
    Ok(offset)
}

#[cfg(test)]
mod tests;
