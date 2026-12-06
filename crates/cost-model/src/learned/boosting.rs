//! Gradient boosting with squared error, as `XGBoost`'s `reg:squarederror`:
//! each tree fit to the residuals of those before it, scaled by a learning
//! rate.

use super::tree::{Tree, TreeShape};

/// How an ensemble is trained.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Boosting {
    /// The trees fit, one a round.
    pub rounds: usize,
    /// The share of each tree's prediction added: smaller learns slower
    /// and overfits less.
    pub learning_rate: f64,
    /// Each tree's shape.
    pub tree: TreeShape,
}

impl Boosting {
    /// Ansor's `XGBoost` settings where they apply, at a depth for features
    /// of a whole kernel: a learning rate of 0.2, leaves of at least 2.
    pub const DEFAULT: Self =
        Self { rounds: 64, learning_rate: 0.2, tree: TreeShape { depth: 6, leaf_rows: 2 } };
}

/// Trees whose scaled sum, over the targets' mean, predicts a target.
#[derive(Clone, PartialEq, Debug)]
pub(crate) struct Ensemble {
    base: f64,
    learning_rate: f64,
    trees: Vec<Tree>,
}

impl Ensemble {
    /// The ensemble `boosting` fits to `targets`, one for each of `rows`.
    pub(crate) fn fit(rows: &[Vec<f64>], targets: &[f64], boosting: Boosting) -> Self {
        let base = mean(targets);
        let mut ensemble = Self { base, learning_rate: boosting.learning_rate, trees: Vec::new() };
        let mut residuals: Vec<f64> = targets.iter().map(|target| target - base).collect();
        for _ in 0..boosting.rounds {
            let tree = Tree::fit(rows, &residuals, boosting.tree);
            for (residual, row) in residuals.iter_mut().zip(rows) {
                *residual = (-boosting.learning_rate).mul_add(tree.predict(row), *residual);
            }
            ensemble.trees.push(tree);
        }
        ensemble
    }

    /// The ensemble's prediction for `row`.
    pub(crate) fn predict(&self, row: &[f64]) -> f64 {
        let trees: f64 = self.trees.iter().map(|tree| tree.predict(row)).sum();
        self.learning_rate.mul_add(trees, self.base)
    }
}

/// The mean of `values`, or 0 for none.
fn mean(values: &[f64]) -> f64 {
    let sum: f64 = values.iter().sum();
    if values.is_empty() { 0.0 } else { sum / super::tree::count(values.len()) }
}

#[cfg(test)]
mod tests {
    use super::{Boosting, Ensemble};
    use crate::learned::tree::TreeShape;

    /// Rows of one feature, 0 to 15, and targets their squares.
    fn squares() -> (Vec<Vec<f64>>, Vec<f64>) {
        let rows: Vec<Vec<f64>> = (0..16).map(|x| vec![f64::from(x)]).collect();
        let targets = (0..16).map(|x| f64::from(x * x)).collect();
        (rows, targets)
    }

    fn squared_error(ensemble: &Ensemble, rows: &[Vec<f64>], targets: &[f64]) -> f64 {
        rows.iter().zip(targets).map(|(row, target)| (ensemble.predict(row) - target).powi(2)).sum()
    }

    #[test]
    fn no_rounds_predict_the_mean() {
        let (rows, targets) = squares();
        let boosting = Boosting { rounds: 0, ..Boosting::DEFAULT };

        let ensemble = Ensemble::fit(&rows, &targets, boosting);

        assert_eq!(ensemble.predict(&[3.0]), 1240.0 / 16.0);
    }

    #[test]
    fn each_round_fits_what_the_last_left() {
        let (rows, targets) = squares();
        let shallow = TreeShape { depth: 1, leaf_rows: 1 };
        let error = |rounds| {
            let boosting = Boosting { rounds, learning_rate: 0.5, tree: shallow };
            squared_error(&Ensemble::fit(&rows, &targets, boosting), &rows, &targets)
        };

        let (none, one, ten, fifty) = (error(0), error(1), error(10), error(50));

        assert!(fifty < ten && ten < one && one < none, "{none} {one} {ten} {fifty}");
        assert!(fifty < none / 100.0, "{none} {fifty}");
    }
}
