{
  inputs.nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";

  outputs =
    { nixpkgs, ... }:
    let
      system = "x86_64-linux";
      lib = nixpkgs.lib;
      # ptxas ships in NVIDIA's unfree CUDA redistributables (nvcc and the packages it
      # pulls in); allow exactly the packages under the CUDA licence and nothing else.
      isCudaLicensed = pkg: builtins.all (l: (l.shortName or "") == "CUDA EULA") (lib.toList pkg.meta.license);
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfreePredicate = isCudaLicensed;
      };
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        packages = with pkgs; [
          cargo
          rustc
          rust-analyzer
          clippy
          rustfmt
          # Python baselines in baselines/.
          uv
          # ptxas, as a test-only checker of emitted PTX; never on the compiler path.
          cudaPackages.cuda_nvcc
          # cuBLAS, the matrix-multiply baseline only ptxc-bench loads; never on the
          # compiler path.
          cudaPackages.libcublas
        ];
        # cargo llvm-cov needs llvm-profdata and llvm-cov from the LLVM rustc was built
        # with; nixpkgs' rustc has no llvm-tools component.
        LLVM_PROFDATA = "${lib.getBin pkgs.rustc.llvmPackages.llvm}/bin/llvm-profdata";
        LLVM_COV = "${lib.getBin pkgs.rustc.llvmPackages.llvm}/bin/llvm-cov";
        # TVM's tensor-core kernels include CUDA's `crt` headers, which no pip CUDA
        # package of the locked NVRTC (13.0.88) ships; the baselines' MetaSchedule
        # run links these, of the same release, beside the pip headers.
        PTXC_CUDA_CRT = "${pkgs.cudaPackages_13_0.cuda_crt}/include/crt";
        # Triton, torch.compile's kernel compiler, finds libcuda through
        # /sbin/ldconfig, which NixOS lacks, unless told the driver's directory.
        TRITON_LIBCUDA_PATH = "/run/opengl-driver/lib";
        # ptxc-cuda dlopens libcuda.so.1, which NixOS keeps in the driver's directory,
        # and ptxc-bench dlopens libcublas.so from its package.
        # uv's standalone Python looks for CA certificates where NixOS keeps none, so
        # baselines' downloads (torchvision weights) need SSL_CERT_FILE; stdenv's setup
        # replaces the variable, so the hook sets it after.
        # The release binaries (ptxc, ptxc-bench) run by name from the checkout the
        # shell is entered in, as direnv enters it at the root.
        shellHook = ''
          export LD_LIBRARY_PATH="/run/opengl-driver/lib:${lib.getLib pkgs.cudaPackages.libcublas}/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          export SSL_CERT_FILE="${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt"
          export PATH="$PWD/target/release:$PATH"
        '';
      };
    };
}
