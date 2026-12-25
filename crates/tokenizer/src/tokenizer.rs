//! `Tokenizer`: text to tokens, by the file a model comes with.

use crate::byte_level::ByteCharacters;
use crate::error::TokenizerError;
use crate::file::{AddedToken, Model, Pattern, PreTokenizer, Split, TokenizerFile};
use crate::merges::{Merges, Pair};
use crate::pieces::{PATTERN, pieces};
use ptxc_core::TokenId;
use std::collections::HashMap;
use unicode_normalization::UnicodeNormalization;

/// How many bytes there are, each a token of its own.
const BYTES: usize = 256;

/// The number of each token of a file, by how it is written there.
type Vocabulary = HashMap<String, i64>;

/// A byte-level BPE tokenizer with its vocabulary.
#[derive(Debug)]
pub struct Tokenizer {
    spellings: Spellings,
    /// The token of each byte.
    of_bytes: [TokenId; BYTES],
    merges: Merges,
    /// The tokens beside the vocabulary, by how they are written.
    added: HashMap<String, TokenId>,
}

impl Tokenizer {
    /// The tokenizer that `json`, a `tokenizer.json`, describes.
    pub fn from_json(json: &[u8]) -> Result<Self, TokenizerError> {
        let file: TokenizerFile = serde_json::from_slice(json)?;
        check_pattern(file.pre_tokenizer)?;
        let Model::Bpe { vocab, merges, .. } = file.model;
        let merges =
            merges.iter().map(|merge| merge_of(&vocab, merge)).collect::<Result<_, _>>()?;
        let spellings = Spellings::of(&vocab, &file.added_tokens)?;
        let of_bytes = spellings.tokens_of_bytes()?;
        let added = file.added_tokens.into_iter();
        let added = added.map(|token| (token.content, TokenId::new(token.id))).collect();
        Ok(Self { spellings, of_bytes, merges, added })
    }

    /// The tokens of `text`, in which no added token is looked for.
    // NOTE: `tokenizers` reads `<|im_end|>` in a text as that token, so a
    // message can end its own turn. Here it is ten characters like any other,
    // and a caller that means the token asks for `added_token`.
    pub fn encode(&self, text: &str) -> Vec<TokenId> {
        let text: String = text.nfc().collect();
        pieces(&text).flat_map(|piece| self.join(piece)).collect()
    }

    /// The added token written `text`, if there is one.
    pub fn added_token(&self, text: &str) -> Option<TokenId> {
        self.added.get(text).copied()
    }

    /// The bytes `token` stands for, which may be only part of a character.
    pub fn bytes(&self, token: TokenId) -> Result<&[u8], TokenizerError> {
        self.spellings.get(token).ok_or(TokenizerError::NoToken(token))
    }

    fn join(&self, piece: &str) -> Vec<TokenId> {
        self.merges.join(piece.bytes().map(|byte| self.of_bytes[usize::from(byte)]))
    }
}

/// Fails unless text is split by the pattern ptxc has a scan for.
fn check_pattern(pre_tokenizer: PreTokenizer) -> Result<(), TokenizerError> {
    let PreTokenizer::Sequence { pretokenizers: (Split::Split { pattern, .. }, _) } = pre_tokenizer;
    let Pattern::Regex(pattern) = pattern;
    if pattern == PATTERN { Ok(()) } else { Err(TokenizerError::Pattern(pattern)) }
}

/// The two tokens a merge names, and the one they join into.
fn merge_of(
    vocab: &Vocabulary,
    (first, second): &(String, String),
) -> Result<(Pair, TokenId), TokenizerError> {
    let token = |written: &str| {
        let number = vocab.get(written).copied().map(TokenId::new);
        number.ok_or_else(|| TokenizerError::Merge(first.clone(), second.clone()))
    };
    Ok(((token(first)?, token(second)?), token(&format!("{first}{second}"))?))
}

/// The bytes each token stands for, by its number.
#[derive(Debug)]
struct Spellings(Vec<Option<Vec<u8>>>);

impl Spellings {
    /// Those of `vocab`, and of `added`, which stand for what they are
    /// written as.
    fn of(vocab: &Vocabulary, added: &[AddedToken]) -> Result<Self, TokenizerError> {
        let characters = ByteCharacters::new();
        let mut spellings = Self(vec![None; vocab.len() + added.len()]);
        for (written, &number) in vocab {
            let bytes = characters.bytes(written);
            let bytes = bytes.ok_or_else(|| TokenizerError::Spelling(written.clone()))?;
            spellings.add((written, number), bytes)?;
        }
        for AddedToken { id, content } in added {
            spellings.add((content, *id), content.clone().into_bytes())?;
        }
        Ok(spellings)
    }

    /// Makes `bytes` the spelling of the token `written` so and numbered
    /// `number`.
    fn add(
        &mut self,
        (written, number): (&str, i64),
        bytes: Vec<u8>,
    ) -> Result<(), TokenizerError> {
        let place = usize::try_from(number).ok().and_then(|place| self.0.get_mut(place));
        let Some(place @ None) = place else {
            return Err(TokenizerError::Number(written.to_owned(), number));
        };
        *place = Some(bytes);
        Ok(())
    }

    fn get(&self, token: TokenId) -> Option<&[u8]> {
        self.0.get(usize::try_from(token.get()).ok()?)?.as_deref()
    }

    /// The token that is each byte alone.
    fn tokens_of_bytes(&self) -> Result<[TokenId; BYTES], TokenizerError> {
        let mut found = [None; BYTES];
        for (number, spelling) in (0..).zip(&self.0) {
            if let Some([byte]) = spelling.as_deref() {
                found[usize::from(*byte)] = Some(TokenId::new(number));
            }
        }
        let mut tokens = [TokenId::new(0); BYTES];
        for ((byte, token), found) in (0..=u8::MAX).zip(&mut tokens).zip(found) {
            *token = found.ok_or(TokenizerError::Byte(byte))?;
        }
        Ok(tokens)
    }
}
