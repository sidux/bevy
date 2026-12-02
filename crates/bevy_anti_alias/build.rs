//! Compiles the MetalFX bridge (`metalfx` feature, Apple targets).
fn main() {
    println!("cargo::rerun-if-changed=src/metalfx/metalfx.m");
    #[cfg(feature = "metalfx")]
    {
        let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
        if os == "macos" || os == "ios" {
            cc::Build::new()
                .file("src/metalfx/metalfx.m")
                .flag("-fobjc-arc")
                .compile("bevy_metalfx");
            println!("cargo::rustc-link-lib=framework=Foundation");
            println!("cargo::rustc-link-lib=framework=Metal");
        }
    }
}
