//! `Merges`: the pairs of tokens BPE joins, and a piece of text joined by
//! them.

use ptxc_core::TokenId;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// Two tokens side by side.
pub(crate) type Pair = (TokenId, TokenId);

/// How early a merge is done: its place in the file.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct Rank(usize);

/// What joining two tokens gives.
#[derive(Clone, Copy, Debug)]
struct Merge {
    rank: Rank,
    joined: TokenId,
}

/// The joins of a vocabulary, by the two tokens each takes.
#[derive(Debug)]
pub(crate) struct Merges(HashMap<Pair, Merge>);

/// A token of a piece being joined, linked to those beside it.
struct Link {
    /// `None` once it has been joined to the token before.
    token: Option<TokenId>,
    before: Option<usize>,
    after: Option<usize>,
}

/// The pairs and what each joins into, the first to be done first.
impl FromIterator<(Pair, TokenId)> for Merges {
    fn from_iter<I: IntoIterator<Item = (Pair, TokenId)>>(merges: I) -> Self {
        let ranked = merges.into_iter().enumerate();
        Self(ranked.map(|(at, (pair, joined))| (pair, Merge { rank: Rank(at), joined })).collect())
    }
}

impl Merges {
    /// `tokens`, one for each byte of a piece, joined until no two side by
    /// side can be: the pair of least rank first, and of those the leftmost.
    pub(crate) fn join(&self, tokens: impl IntoIterator<Item = TokenId>) -> Vec<TokenId> {
        let mut links = linked(tokens);
        let mut waiting: BinaryHeap<_> =
            (0..links.len()).filter_map(|at| self.waiting_at(&links, at)).collect();
        while let Some(Reverse((rank, at))) = waiting.pop() {
            let merge = self.merge_at(&links, at).filter(|merge| merge.rank == rank);
            let (Some(merge), Some(next)) = (merge, links[at].after) else { continue };
            links[at].token = Some(merge.joined);
            links[next].token = None;
            links[at].after = links[next].after;
            if let Some(after) = links[at].after {
                links[after].before = Some(at);
            }
            let beside = [links[at].before, Some(at)].into_iter().flatten();
            waiting.extend(beside.filter_map(|at| self.waiting_at(&links, at)));
        }
        links.into_iter().filter_map(|link| link.token).collect()
    }

    /// The merge of the token at `at` and the one after it, if there is one.
    fn merge_at(&self, links: &[Link], at: usize) -> Option<Merge> {
        let link = &links[at];
        let next = links[link.after?].token?;
        self.0.get(&(link.token?, next)).copied()
    }

    /// That merge as the queue orders it.
    fn waiting_at(&self, links: &[Link], at: usize) -> Option<Reverse<(Rank, usize)>> {
        self.merge_at(links, at).map(|merge| Reverse((merge.rank, at)))
    }
}

fn linked(tokens: impl IntoIterator<Item = TokenId>) -> Vec<Link> {
    let mut links: Vec<Link> = Vec::new();
    for token in tokens {
        let at = links.len();
        if let Some(last) = links.last_mut() {
            last.after = Some(at);
        }
        links.push(Link { token: Some(token), before: at.checked_sub(1), after: None });
    }
    links
}
