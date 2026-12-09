fn main() {
    #[cfg(feature = "hyperclock")]
    {
        const SOURCE: &str = "src/batch_insert/hyperclock.cc";
        println!("cargo:rerun-if-changed={SOURCE}");
        cc::Build::new()
            .cpp(true)
            .std("c++17")
            .file(SOURCE)
            .compile("diskann_hyperclock");
        println!("cargo:rustc-link-lib=dylib=rocksdb");
    }
}
