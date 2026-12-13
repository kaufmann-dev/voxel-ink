#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
#![forbid(unsafe_code)]

use std::{path::PathBuf, process::ExitCode, sync::Arc};

use voxel_ink::{
    VoxelInkApp,
    renderer::{MSAA_SAMPLES, leak_compute_supported},
};

const LOGO_BYTES: &[u8] = include_bytes!("../assets/voxel-ink.png");

fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("voxel_ink=info")),
        )
        .with_target(false)
        .compact()
        .init();

    let initial_path = match parse_arguments() {
        Ok(path) => path,
        Err(usage) => {
            eprintln!("{usage}");
            return ExitCode::from(2);
        }
    };
    match run(initial_path) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("VoxelInk could not start: {error}");
            rfd::MessageDialog::new()
                .set_level(rfd::MessageLevel::Error)
                .set_title("VoxelInk could not start")
                .set_description(format!(
                    "{error}\n\nVoxelInk needs a graphics driver with Vulkan, Metal, DirectX 12 \
                     or OpenGL ES 3."
                ))
                .show();
            ExitCode::FAILURE
        }
    }
}

fn run(initial_path: Option<PathBuf>) -> eframe::Result {
    let icon = eframe::icon_data::from_png_bytes(LOGO_BYTES)
        .expect("the embedded VoxelInk logo must be valid");
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.instance_descriptor.backends = platform_backends();
    setup.power_preference = wgpu::PowerPreference::HighPerformance;
    setup.native_adapter_selector = Some(Arc::new(select_adapter));
    setup.device_descriptor = Arc::new(|adapter| {
        let base_limits = if adapter.get_info().backend == wgpu::Backend::Gl {
            if leak_compute_supported(adapter) {
                wgpu::Limits::downlevel_defaults()
            } else {
                wgpu::Limits::downlevel_webgl2_defaults()
            }
        } else {
            wgpu::Limits::default()
        };
        wgpu::DeviceDescriptor {
            label: Some("VoxelInk wgpu device"),
            required_limits: wgpu::Limits {
                max_texture_dimension_2d: 8192,
                ..base_limits
            },
            ..Default::default()
        }
    });
    let mut options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("VoxelInk")
            .with_app_id("voxel-ink")
            .with_inner_size([1280.0, 820.0])
            .with_min_inner_size([900.0, 620.0])
            .with_icon(icon),
        renderer: eframe::Renderer::Wgpu,
        multisampling: MSAA_SAMPLES as u16,
        depth_buffer: 32,
        centered: true,
        ..Default::default()
    };
    options.wgpu_options.wgpu_setup = setup.into();
    eframe::run_native(
        "VoxelInk",
        options,
        Box::new(move |creation_context| {
            Ok(Box::new(VoxelInkApp::new(
                creation_context,
                initial_path.clone(),
            )))
        }),
    )
}

fn parse_arguments() -> std::result::Result<Option<PathBuf>, String> {
    let mut arguments = std::env::args_os();
    let executable = arguments.next();
    let path = arguments.next();
    if arguments.next().is_some() {
        let executable = executable
            .as_deref()
            .and_then(|argument| std::path::Path::new(argument).file_name())
            .and_then(|name| name.to_str())
            .unwrap_or("voxel-ink");
        return Err(format!("usage: {executable} [FILE]"));
    }
    Ok(path.map(PathBuf::from))
}

fn platform_backends() -> wgpu::Backends {
    #[cfg(target_os = "linux")]
    {
        wgpu::Backends::VULKAN | wgpu::Backends::GL
    }
    #[cfg(windows)]
    {
        wgpu::Backends::DX12 | wgpu::Backends::VULKAN
    }
    #[cfg(target_os = "macos")]
    {
        wgpu::Backends::METAL
    }
    #[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
    {
        wgpu::Backends::PRIMARY
    }
}

fn backend_priority(backend: wgpu::Backend) -> u8 {
    #[cfg(target_os = "linux")]
    {
        match backend {
            wgpu::Backend::Vulkan => 0,
            wgpu::Backend::Gl => 1,
            _ => 2,
        }
    }
    #[cfg(windows)]
    {
        match backend {
            wgpu::Backend::Dx12 => 0,
            wgpu::Backend::Vulkan => 1,
            _ => 2,
        }
    }
    #[cfg(target_os = "macos")]
    {
        match backend {
            wgpu::Backend::Metal => 0,
            _ => 1,
        }
    }
    #[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
    {
        match backend {
            wgpu::Backend::Vulkan | wgpu::Backend::Metal | wgpu::Backend::Dx12 => 0,
            wgpu::Backend::Gl => 1,
            _ => 2,
        }
    }
}

fn select_adapter(
    adapters: &[wgpu::Adapter],
    surface: Option<&wgpu::Surface<'_>>,
) -> std::result::Result<wgpu::Adapter, String> {
    adapters
        .iter()
        .filter(|adapter| surface.is_none_or(|surface| adapter.is_surface_supported(surface)))
        .min_by_key(|adapter| {
            let info = adapter.get_info();
            let backend = backend_priority(info.backend);
            let device = match info.device_type {
                wgpu::DeviceType::DiscreteGpu => 0,
                wgpu::DeviceType::IntegratedGpu => 1,
                wgpu::DeviceType::VirtualGpu => 2,
                wgpu::DeviceType::Other => 3,
                wgpu::DeviceType::Cpu => 4,
            };
            (backend, device)
        })
        .cloned()
        .ok_or_else(|| {
            "no compatible Vulkan, Metal, DirectX 12, or OpenGL ES adapter can present to this display"
                .to_owned()
        })
}

#[cfg(test)]
mod tests {
    use voxel_ink::renderer::MSAA_SAMPLES;

    use super::backend_priority;

    #[test]
    fn backend_priority_prefers_the_native_platform_api() {
        #[cfg(target_os = "linux")]
        assert!(backend_priority(wgpu::Backend::Vulkan) < backend_priority(wgpu::Backend::Gl));
        #[cfg(windows)]
        assert!(backend_priority(wgpu::Backend::Dx12) < backend_priority(wgpu::Backend::Vulkan));
        #[cfg(target_os = "macos")]
        assert!(backend_priority(wgpu::Backend::Metal) < backend_priority(wgpu::Backend::Gl));
    }

    #[test]
    fn native_and_volume_rendering_share_four_sample_msaa() {
        assert_eq!(MSAA_SAMPLES, 4);
    }
}
