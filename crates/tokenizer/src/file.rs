//! `tokenizer.json`, as Hugging Face's `tokenizers` writes it, read only as
//! far as ptxc's tokenizers go: any other part or kind of part is an error.

use serde::Deserialize;
use std::collections::HashMap;

/// The file.
#[derive(Debug, Deserialize)]
pub(crate) struct TokenizerFile {
    pub(crate) added_tokens: Vec<AddedToken>,
    #[serde(rename = "normalizer")]
    _normalizer: Normalizer,
    pub(crate) pre_tokenizer: PreTokenizer,
    #[serde(rename = "post_processor")]
    _post_processor: BytesOnly,
    #[serde(rename = "decoder")]
    _decoder: BytesOnly,
    pub(crate) model: Model,
}

/// A token beside the vocabulary, such as `<|im_end|>`.
#[derive(Debug, Deserialize)]
pub(crate) struct AddedToken {
    pub(crate) id: i64,
    pub(crate) content: String,
}

/// What text goes through before it is split: NFC, and nothing else.
#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
enum Normalizer {
    #[serde(rename = "NFC")]
    Nfc,
}

/// How text is split before BPE: by a pattern, then into bytes.
#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
pub(crate) enum PreTokenizer {
    Sequence { pretokenizers: (Split, ByteLevel) },
}

/// A split into the matches of a pattern.
#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
pub(crate) enum Split {
    Split {
        pattern: Pattern,
        #[serde(rename = "behavior")]
        _behavior: Isolated,
        #[serde(rename = "invert")]
        _invert: False,
    },
}

#[derive(Debug, Deserialize)]
pub(crate) enum Pattern {
    Regex(String),
}

/// Each match is a piece, and so is what lies between two.
#[derive(Debug, Deserialize)]
pub(crate) enum Isolated {
    Isolated,
}

/// GPT-2's characters for bytes, with no pattern and no space of their own.
#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
pub(crate) enum ByteLevel {
    ByteLevel {
        #[serde(rename = "add_prefix_space")]
        _add_prefix_space: False,
        #[serde(rename = "use_regex")]
        _use_regex: False,
    },
}

/// A stage that adds no token and only knows GPT-2's characters for bytes.
#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
enum BytesOnly {
    ByteLevel,
}

/// The vocabulary and the merges.
#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
pub(crate) enum Model {
    #[serde(rename = "BPE")]
    Bpe {
        vocab: HashMap<String, i64>,
        merges: Vec<(String, String)>,
        #[serde(rename = "ignore_merges")]
        _ignore_merges: False,
        #[serde(rename = "dropout")]
        _dropout: (),
        #[serde(rename = "continuing_subword_prefix")]
        _prefix: NoAffix,
        #[serde(rename = "end_of_word_suffix")]
        _suffix: NoAffix,
    },
}

/// An option that ptxc's tokenizers do not have, turned off.
#[derive(Debug, Deserialize)]
#[serde(try_from = "bool")]
pub(crate) struct False;

impl TryFrom<bool> for False {
    type Error = &'static str;

    fn try_from(is_on: bool) -> Result<Self, Self::Error> {
        if is_on { Err("an option that is on and not supported") } else { Ok(Self) }
    }
}

/// What other vocabularies write around part of a word: absent, or empty.
#[derive(Debug, Deserialize)]
#[serde(try_from = "Option<String>")]
pub(crate) struct NoAffix;

impl TryFrom<Option<String>> for NoAffix {
    type Error = String;

    fn try_from(affix: Option<String>) -> Result<Self, Self::Error> {
        match affix {
            Some(affix) if !affix.is_empty() => {
                Err(format!("the affix {affix:?} is not supported"))
            }
            _ => Ok(Self),
        }
    }
}
