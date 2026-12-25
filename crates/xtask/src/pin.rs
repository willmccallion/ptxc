//! The pinned ONNX release (D31): `onnx.proto` and the node tests both come
//! from it.

/// The ONNX release tag.
pub(crate) const ONNX_TAG: &str = "v1.22.0";

/// A download's exact size in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DownloadSize(pub(crate) u64);

/// How an archive is packed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Packing {
    /// A gzipped tarball.
    TarGz,
    /// A plain tarball.
    Tar,
}

/// What a download holds, and what of it is kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Contents {
    /// An archive, of which the directory `prefix` is unpacked.
    Archive { packing: Packing, prefix: &'static str },
    /// One file, kept as `name`.
    File { name: &'static str },
}

/// A download, its expected SHA-256, and what of it is kept.
#[derive(Debug)]
pub(crate) struct PinnedDownload {
    pub(crate) url: &'static str,
    /// Lowercase hex.
    pub(crate) sha256: &'static str,
    /// The download's exact size; it stops past it.
    pub(crate) size: DownloadSize,
    pub(crate) contents: Contents,
}

/// ONNX's source distribution on PyPI, which never replaces a published file.
pub(crate) const ONNX_SDIST: PinnedDownload = PinnedDownload {
    url: "https://files.pythonhosted.org/packages/04/19/8ea73a64b368b75fe339771a20a02bc61ea1f551484c9e3d9d0bfbd0450f/onnx-1.22.0.tar.gz",
    sha256: "ef40c0aaf0b643857ea9306fc7eddce17eaf9fb0407e4801f1fc5758443a38e0",
    size: DownloadSize(12_024_721),
    contents: Contents::Archive {
        packing: Packing::TarGz,
        prefix: "onnx-1.22.0/onnx/backend/test/data/node",
    },
};

/// ImageNetV2's matched-frequency test set (MIT licence), an interim stand-in
/// for the ImageNet validation set (D35). The file is a plain tarball despite
/// its `.tar.gz` name; the digest is its Git LFS object id.
pub(crate) const IMAGENET_V2: PinnedDownload = PinnedDownload {
    url: "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/d626240be2538720e83103a0e1178d24aca8b12c/imagenetv2-matched-frequency.tar.gz",
    sha256: "f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c",
    size: DownloadSize(1_264_079_360),
    contents: Contents::Archive {
        packing: Packing::Tar,
        prefix: "imagenetv2-matched-frequency-format-val",
    },
};

/// WikiText-2's raw test split (CC BY-SA 3.0), the language models'
/// perplexity data, as Hugging Face's `Salesforce/wikitext` stores it: one
/// parquet file, whose digest is its Git LFS object id.
pub(crate) const WIKITEXT_2_TEST: PinnedDownload = PinnedDownload {
    url: "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet",
    sha256: "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
    size: DownloadSize(732_610),
    contents: Contents::File { name: "test.parquet" },
};

/// WikiText-2's raw training split, from which the text a language model is
/// calibrated on comes.
pub(crate) const WIKITEXT_2_TRAIN: PinnedDownload = PinnedDownload {
    url: "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet",
    sha256: "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    size: DownloadSize(6_357_543),
    contents: Contents::File { name: "train.parquet" },
};

/// GLUE's SST-2 validation split, the 872 sentences BERT-base's sentiment
/// accuracy is measured on (D156).
pub(crate) const SST2_VALIDATION: PinnedDownload = PinnedDownload {
    url: "https://huggingface.co/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2/validation-00000-of-00001.parquet",
    sha256: "a1371f3b3a7b0bcefa8388799a9359dc3ce76c349cc0079507a7991364fd2a9b",
    size: DownloadSize(72_819),
    contents: Contents::File { name: "validation.parquet" },
};

/// GLUE's SST-2 training split, from which its calibration sentences come.
pub(crate) const SST2_TRAIN: PinnedDownload = PinnedDownload {
    url: "https://huggingface.co/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2/train-00000-of-00001.parquet",
    sha256: "66a253e67968acfabcbe49dbe9da964b42ac1c851c40ab760e8c8942efdb3229",
    size: DownloadSize(3_110_468),
    contents: Contents::File { name: "train.parquet" },
};
