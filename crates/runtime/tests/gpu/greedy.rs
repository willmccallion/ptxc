//! Qwen3's greedy replies to a fixed set of conversations, against
//! PyTorch's. The conversations and the replies come from `baselines/`; a
//! missing one fails with the command that makes it.

use crate::device::device;
use crate::models::decoder_programs;
use ptxc_core::float::Bf16;
use ptxc_core::{Dim, HostTensor, TensorData, TokenId};
use ptxc_runtime::Decoder;
use ptxc_testkit::compare::{Tolerance, compare};
use ptxc_testkit::models::QWEN3_BF16;
use ptxc_testkit::reference::{Conversations, LanguageModel, Tool, inputs, reference};
use std::path::Path;

/// Room for the longest conversation and its reply, and for prompt programs
/// that read many tokens a run.
const CONTEXT: Dim = Dim::new(512);

/// How far apart PyTorch's logits for its token and ptxc's may be (D186): two
/// steps of bf16, what rounding each tool's two logits to it, by up to half a
/// step, can put between two that are as high.
const NEAR_TIE: Tolerance = Tolerance::Steps(2);

/// A token PyTorch took, and the one ptxc found likeliest in its place.
#[derive(Debug)]
#[expect(dead_code, reason = "read by its Debug form, where a test fails")]
struct Difference {
    at: usize,
    pytorch: usize,
    ptxc: usize,
    /// PyTorch's logits of the two, the first the higher.
    logits: [Bf16; 2],
}

/// Checks `model`, reading the conversation in `part` and then PyTorch's reply
/// to it, against each token PyTorch takes.
///
/// PyTorch's tokens are read whichever `model` finds likeliest, so that all
/// of a reply is compared and not only the part before a first difference.
fn check_reply(model: &mut Decoder, onnx: &Path, part: &Path) {
    let tool = Tool::PyTorchGreedy(QWEN3_BF16.export);
    let reply = reference(tool, onnx, part).unwrap_or_else(|error| panic!("{error}"));
    let (taken, taken_by) = (token_ids(&reply[0]), logits_of(&reply[1]));
    let vocabulary = taken_by.len() / taken.len();
    let mut logits = model.read_whole(&token_ids(&inputs(part).unwrap()[0])).unwrap();
    for (at, (&token, theirs)) in taken.iter().zip(taken_by.chunks_exact(vocabulary)).enumerate() {
        let pytorch = usize::try_from(token.get()).unwrap();
        let ptxc = likeliest(logits_of(&logits));
        let difference = Difference { at, pytorch, ptxc, logits: [theirs[pytorch], theirs[ptxc]] };
        assert!(is_near_tie(difference.logits), "{}: {difference:?}", part.display());
        logits = model.read(&[token]).unwrap();
    }
}

fn is_near_tie(logits: [Bf16; 2]) -> bool {
    let [taken, other] = logits.map(|logit| HostTensor::vector(vec![logit].into()));
    compare(&other, &taken, NEAR_TIE).is_ok()
}

fn token_ids(tensor: &HostTensor) -> Vec<TokenId> {
    let TensorData::I64(ids) = tensor.data() else { panic!("tokens are i64") };
    ids.iter().copied().map(TokenId::new).collect()
}

fn logits_of(tensor: &HostTensor) -> &[Bf16] {
    let TensorData::Bf16(logits) = tensor.data() else { panic!("the logits are bf16") };
    logits
}

/// The token of the highest of `logits`, the first of equal ones.
fn likeliest(logits: &[Bf16]) -> usize {
    let score = |token: usize| logits[token].to_f64();
    (0..logits.len()).rev().max_by(|&a, &b| score(a).total_cmp(&score(b))).unwrap()
}

#[test]
#[ignore = "needs the bf16 Qwen3 export, the conversations and PyTorch's greedy replies to them"]
fn qwen3_picks_pytorch_s_tokens_or_ones_that_all_but_tie_with_them() {
    let onnx = QWEN3_BF16.model().unwrap_or_else(|error| panic!("{error}"));
    let conversations = Conversations { model: LanguageModel::Qwen3 };
    let parts = conversations.parts().unwrap_or_else(|error| panic!("{error}"));
    let programs = decoder_programs(&QWEN3_BF16, CONTEXT);
    let mut model = Decoder::load(programs, CONTEXT, device()).unwrap();

    for part in &parts {
        check_reply(&mut model, &onnx, part);
    }
}
