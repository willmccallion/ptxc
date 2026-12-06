//! A workload's key: its definition apart from its name, written and read
//! as 16 hexadecimal digits.

use ptxc_core::{DType, Dim, Shape};
use ptxc_loop::{
    ComputeBuilder, ComputeDef, ComputeName, TensorExpr, TensorName, VarName, WorkloadKey,
};

/// `y[i] = x[i]` over `length` elements, named `name`.
fn copy(name: &str, length: u64) -> ComputeDef {
    let mut compute = ComputeBuilder::new(ComputeName::new(name));
    let shape = Shape::new(vec![Dim::new(length)]).unwrap();
    let x = compute.input(TensorName::new("x"), DType::F32, shape);
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(length));
    compute.output(TensorName::new("y"), TensorExpr::load(x, vec![i]));
    compute.finish().unwrap()
}

#[test]
fn a_workload_s_key_ignores_its_name_and_tells_shapes_apart() {
    let key = WorkloadKey::of(&copy("copy_3", 64));

    assert_eq!(key, WorkloadKey::of(&copy("copy_7", 64)));
    assert_ne!(key, WorkloadKey::of(&copy("copy_3", 65)));
}

#[test]
fn a_key_reads_back_from_the_16_digits_it_is_written_as() {
    let key = WorkloadKey::of(&copy("copy", 64));

    let written = key.to_string();

    assert_eq!(written.len(), 16);
    assert_eq!(written.parse::<WorkloadKey>(), Ok(key));
    assert!("not hex".parse::<WorkloadKey>().is_err());
}
