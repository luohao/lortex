// SPDX-License-Identifier: Apache-2.0
// Build script to generate Rust types from Lance protobuf definitions

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Tell Cargo to rerun this if the proto files change
    println!("cargo:rerun-if-changed=protos/encodings_v2_1.proto");
    println!("cargo:rerun-if-changed=protos/file2.proto");
    println!("cargo:rerun-if-changed=protos/schema.proto");

    // Use protox to compile protos (pure Rust, no external protoc needed)
    let file_descriptors = protox::compile(
        &[
            "protos/encodings_v2_1.proto",
            "protos/file2.proto",
            "protos/schema.proto",
        ],
        &["protos/"],
    )?;

    // Configure prost-build
    let mut config = prost_build::Config::new();

    // Use BTreeMap for deterministic ordering
    config.btree_map(["."]);

    // Generate the Rust types from the compiled file descriptors
    config.compile_fds(file_descriptors)?;

    Ok(())
}
