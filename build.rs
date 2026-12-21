fn main() {
    println!("cargo:rerun-if-changed=assets/voxel-ink.ico");
    #[cfg(windows)]
    if std::env::var_os("CARGO_CFG_WINDOWS").is_some() {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/voxel-ink.ico")
            .set("ProductName", "VoxelInk")
            .set("FileDescription", "Inspect and edit volumetric voxel masks")
            .set("OriginalFilename", "voxel-ink.exe")
            .set("InternalName", "voxel-ink")
            .set("LegalCopyright", "Copyright David Kaufmann");
        res.compile()
            .expect("failed to compile Windows icon and version resources");
    }
}
