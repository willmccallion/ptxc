//! A regression tree fit by least squares, as each round of gradient
//! boosting fits one: every split the one that most reduces the squared
//! error of its two sides.

use std::cmp::Ordering;

/// How large a tree may grow.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TreeShape {
    /// The most splits from the root to a leaf.
    pub depth: usize,
    /// The fewest rows a leaf may hold.
    pub leaf_rows: usize,
}

/// A fitted tree: its nodes, the root first.
#[derive(Clone, PartialEq, Debug)]
pub(crate) struct Tree {
    nodes: Vec<Node>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Node {
    /// The mean target of the rows that reach it.
    Leaf(f64),
    /// Rows whose `feature` is below `threshold` go to `below`, the rest to
    /// `above`; both index the tree's nodes.
    Split { feature: usize, threshold: f64, below: usize, above: usize },
}

/// The split of a set of rows that most reduces their squared error.
struct BestSplit {
    feature: usize,
    threshold: f64,
    /// Each side's squared sum of targets over its count, summed: the
    /// larger, the smaller the sides' squared error.
    score: f64,
}

impl Tree {
    /// The tree of `shape` fit to `targets`, one for each of `rows`.
    pub(crate) fn fit(rows: &[Vec<f64>], targets: &[f64], shape: TreeShape) -> Self {
        let mut tree = Self { nodes: Vec::new() };
        let all: Vec<usize> = (0..rows.len()).collect();
        let _root = tree.grow(Sample { rows, targets }, all, shape.depth, shape.leaf_rows);
        tree
    }

    /// The tree's value for `row`.
    pub(crate) fn predict(&self, row: &[f64]) -> f64 {
        let mut at = 0;
        loop {
            match self.nodes[at] {
                Node::Leaf(value) => return value,
                Node::Split { feature, threshold, below, above } => {
                    at = if row[feature] < threshold { below } else { above };
                }
            }
        }
    }

    /// Adds the subtree fit to `chosen` rows, splitting at most `depth`
    /// more times, and returns its root's index.
    fn grow(&mut self, sample: Sample<'_>, chosen: Vec<usize>, depth: usize, leaf: usize) -> usize {
        let at = self.nodes.len();
        self.nodes.push(Node::Leaf(sample.mean(&chosen)));
        let Some(split) = (depth > 0).then(|| sample.best_split(&chosen, leaf)).flatten() else {
            return at;
        };
        let (below, above): (Vec<usize>, Vec<usize>) =
            chosen.into_iter().partition(|&row| sample.rows[row][split.feature] < split.threshold);
        let below = self.grow(sample, below, depth - 1, leaf);
        let above = self.grow(sample, above, depth - 1, leaf);
        self.nodes[at] =
            Node::Split { feature: split.feature, threshold: split.threshold, below, above };
        at
    }
}

/// The rows a tree is fit to and their targets.
#[derive(Clone, Copy)]
struct Sample<'s> {
    rows: &'s [Vec<f64>],
    targets: &'s [f64],
}

impl Sample<'_> {
    /// The mean target of `chosen` rows, or 0 for none.
    fn mean(self, chosen: &[usize]) -> f64 {
        let sum: f64 = chosen.iter().map(|&row| self.targets[row]).sum();
        if chosen.is_empty() { 0.0 } else { sum / count(chosen.len()) }
    }

    /// The split of `chosen` rows with the best score that leaves at least
    /// `leaf` rows on each side, or none where no split reduces the error:
    /// where none scores above the rows' squared sum over their count.
    fn best_split(self, chosen: &[usize], leaf: usize) -> Option<BestSplit> {
        let features = self.rows.first().map_or(0, Vec::len);
        let total: f64 = chosen.iter().map(|&row| self.targets[row]).sum();
        let unsplit = total * total / count(chosen.len());
        (0..features)
            .filter_map(|feature| self.best_split_on(chosen, feature, leaf))
            .max_by(|a, b| a.score.total_cmp(&b.score))
            .filter(|split| split.score > unsplit)
    }

    /// The best split of `chosen` rows on `feature`: between two distinct
    /// neighbouring values, maximising the squared sums of each side over
    /// its count, which is minimising their squared error.
    fn best_split_on(self, chosen: &[usize], feature: usize, leaf: usize) -> Option<BestSplit> {
        let mut sorted = chosen.to_vec();
        sorted.sort_by(|&a, &b| self.value(a, feature).total_cmp(&self.value(b, feature)));
        let total: f64 = sorted.iter().map(|&row| self.targets[row]).sum();
        let mut below_sum = 0.0;
        let mut best: Option<BestSplit> = None;
        for (taken, pair) in sorted.windows(2).enumerate() {
            below_sum += self.targets[pair[0]];
            let below = taken + 1;
            let above = sorted.len() - below;
            let (lower, upper) = (self.value(pair[0], feature), self.value(pair[1], feature));
            if below < leaf || above < leaf || lower.total_cmp(&upper) == Ordering::Equal {
                continue;
            }
            let above_sum = total - below_sum;
            let score = below_sum * below_sum / count(below) + above_sum * above_sum / count(above);
            if best.as_ref().is_none_or(|best| score > best.score) {
                best = Some(BestSplit { feature, threshold: lower.midpoint(upper), score });
            }
        }
        best
    }

    fn value(self, row: usize, feature: usize) -> f64 {
        self.rows[row][feature]
    }
}

/// `rows` as a float; trees hold far fewer than 2^53 rows.
#[allow(clippy::cast_precision_loss, reason = "counts below 2^53 convert exactly")]
pub(super) const fn count(rows: usize) -> f64 {
    rows as f64
}

#[cfg(test)]
mod tests {
    use super::{Tree, TreeShape};

    /// Rows of one feature, 1 to 8, and a step from 0 to 1 at 5.
    fn step() -> (Vec<Vec<f64>>, Vec<f64>) {
        let rows: Vec<Vec<f64>> = (1..=8).map(|x| vec![f64::from(x)]).collect();
        let targets = (1..=8).map(|x| if x < 5 { 0.0 } else { 1.0 }).collect();
        (rows, targets)
    }

    #[test]
    fn a_split_between_neighbouring_values_fits_a_step() {
        let (rows, targets) = step();

        let tree = Tree::fit(&rows, &targets, TreeShape { depth: 1, leaf_rows: 1 });

        assert_eq!(tree.predict(&[4.0]), 0.0);
        assert_eq!(tree.predict(&[4.5]), 1.0);
    }

    #[test]
    fn a_split_may_set_apart_the_first_row_alone() {
        let rows: Vec<Vec<f64>> = (1..=4).map(|x| vec![f64::from(x)]).collect();

        let tree = Tree::fit(&rows, &[10.0, 0.0, 0.0, 0.0], TreeShape { depth: 1, leaf_rows: 1 });

        assert_eq!((tree.predict(&[1.0]), tree.predict(&[2.0])), (10.0, 0.0));
    }

    #[test]
    fn a_split_may_leave_exactly_its_least_rows_a_side() {
        let rows: Vec<Vec<f64>> = (1..=4).map(|x| vec![f64::from(x)]).collect();

        let tree = Tree::fit(&rows, &[10.0, 10.0, 0.0, 0.0], TreeShape { depth: 1, leaf_rows: 2 });

        assert_eq!((tree.predict(&[1.0]), tree.predict(&[4.0])), (10.0, 0.0));
    }

    #[test]
    fn a_tree_of_depth_d_predicts_at_most_2_to_the_d_values() {
        let rows: Vec<Vec<f64>> = (0..16).map(|x| vec![f64::from(x)]).collect();
        let targets: Vec<f64> = (0..16).map(f64::from).collect();
        let distinct = |depth| {
            let tree = Tree::fit(&rows, &targets, TreeShape { depth, leaf_rows: 1 });
            let mut values: Vec<f64> = rows.iter().map(|row| tree.predict(row)).collect();
            values.dedup();
            values.len()
        };

        assert_eq!((distinct(1), distinct(2), distinct(4)), (2, 4, 16));
    }

    #[test]
    fn a_tree_of_no_depth_predicts_the_mean() {
        let (rows, targets) = step();

        let tree = Tree::fit(&rows, &targets, TreeShape { depth: 0, leaf_rows: 1 });

        assert_eq!(tree.predict(&[1.0]), 0.5);
    }

    #[test]
    fn a_split_leaves_each_side_at_least_its_rows() {
        // The step would leave 4 a side; leaves of 5 forbid every split.
        let (rows, targets) = step();

        let tree = Tree::fit(&rows, &targets, TreeShape { depth: 3, leaf_rows: 5 });

        assert_eq!(tree.predict(&[1.0]), 0.5);
    }

    #[test]
    fn the_feature_that_separates_the_targets_is_split_on() {
        // The first feature is constant, the second tells the targets apart.
        let rows = vec![vec![1.0, 1.0], vec![1.0, 2.0], vec![1.0, 3.0], vec![1.0, 4.0]];
        let targets = [5.0, 5.0, 9.0, 9.0];

        let tree = Tree::fit(&rows, &targets, TreeShape { depth: 2, leaf_rows: 1 });

        assert_eq!((tree.predict(&[1.0, 2.0]), tree.predict(&[1.0, 3.0])), (5.0, 9.0));
    }
}
