//! The characters GPT-2's vocabulary files write bytes in: a byte that
//! prints is itself, and the rest take the characters from U+0100 on.

/// The first character that stands for a byte that does not print.
const FIRST_STAND_IN: u32 = 0x100;

/// Whether `byte` stands for itself, as GPT-2's `bytes_to_unicode` has it.
const fn is_itself(byte: u8) -> bool {
    matches!(byte, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF)
}

/// Reads tokens as they are written into the bytes they are.
#[derive(Debug)]
pub(crate) struct ByteCharacters {
    /// The bytes that do not stand for themselves, in the order of their
    /// characters.
    stood_in_for: Vec<u8>,
}

impl ByteCharacters {
    pub(crate) fn new() -> Self {
        Self { stood_in_for: (0..=u8::MAX).filter(|&byte| !is_itself(byte)).collect() }
    }

    /// The byte `character` stands for.
    fn byte(&self, character: char) -> Option<u8> {
        let code = u32::from(character);
        let Some(place) = code.checked_sub(FIRST_STAND_IN) else {
            return u8::try_from(code).ok().filter(|&byte| is_itself(byte));
        };
        self.stood_in_for.get(usize::try_from(place).ok()?).copied()
    }

    /// The bytes `token` stands for, if each of its characters does for one.
    pub(crate) fn bytes(&self, token: &str) -> Option<Vec<u8>> {
        token.chars().map(|character| self.byte(character)).collect()
    }
}
