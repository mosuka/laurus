//! The buffers rkyv payloads are read into (Issue #1977).
//!
//! rkyv checks, as it validates an archive, that every value is aligned for
//! its type, and refuses the archive otherwise. A `Vec<u8>` is only
//! guaranteed an alignment of 1, so a payload read into one decoded only
//! because the allocator happened to align the `Vec` further: an allocator
//! that does not would fail every DocValues read and stop WAL replay at the
//! first record. Every reader of an rkyv payload therefore reads it with
//! [`read_aligned`], into an [`AlignedVec`] aligned as [`rkyv::to_bytes`]
//! aligns what it writes.

use std::io::Read;

use rkyv::util::AlignedVec;

/// Read `len` bytes of `input` into a new buffer aligned for any archived
/// value.
///
/// # Arguments
///
/// * `input` - The reader, at the start of the payload.
/// * `len` - The payload's length in bytes.
///
/// # Errors
///
/// Returns the error of `read_exact`, such as an unexpected end of `input`.
pub(crate) fn read_aligned<R: Read + ?Sized>(
    input: &mut R,
    len: usize,
) -> std::io::Result<AlignedVec> {
    let mut buffer = AlignedVec::with_capacity(len);
    buffer.resize(len, 0);
    input.read_exact(&mut buffer)?;
    Ok(buffer)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The buffer holds the bytes read, at an address aligned as
    /// `rkyv::to_bytes` aligns its output.
    #[test]
    fn reads_the_payload_into_an_aligned_buffer() {
        let source: Vec<u8> = (0..100).collect();
        let mut input = &source[..];
        let buffer = read_aligned(&mut input, 37).unwrap();
        assert_eq!(&buffer[..], &source[..37]);
        assert_eq!(buffer.as_ptr() as usize % AlignedVec::<16>::ALIGNMENT, 0);
        assert_eq!(input.len(), 63, "the rest is left unread");
        let mut short = &source[..10];
        assert!(read_aligned(&mut short, 11).is_err());
    }
}
