use ash::{vk, Entry};
use glfw::{Action, Key, WindowEvent};
use std::ffi::CString;
use ash::extensions::khr::Surface;

fn recreate_swapchain(
    device: &ash::Device,
    surface_loader: &Surface,
    swapchain_loader: &ash::extensions::khr::Swapchain,
    physical_device: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    render_pass: vk::RenderPass,
    _pipeline_layout: vk::PipelineLayout,
    graphics_pipeline: vk::Pipeline,
    command_pool: vk::CommandPool,
    _window: &mut glfw::Window,
) -> (
    vk::SwapchainKHR,
    Vec<vk::ImageView>,
    Vec<vk::Framebuffer>,
    Vec<vk::CommandBuffer>,
    vk::Extent2D
) {
    unsafe { device.device_wait_idle().unwrap(); }
    // Destroy old resources
    // (In a real app, keep track of old swapchain to destroy after new one is created)
    // Query new surface capabilities
    let surface_caps = unsafe {
        surface_loader.get_physical_device_surface_capabilities(physical_device, surface)
            .expect("Failed to get surface capabilities")
    };
    let surface_formats = unsafe {
        surface_loader.get_physical_device_surface_formats(physical_device, surface)
            .expect("Failed to get surface formats")
    };
    let surface_format = surface_formats
        .iter()
        .find(|sf| sf.format == vk::Format::B8G8R8A8_SRGB)
        .cloned()
        .unwrap_or(surface_formats[0]);
    let present_modes = unsafe {
        surface_loader.get_physical_device_surface_present_modes(physical_device, surface)
            .expect("Failed to get present modes")
    };
    let present_mode = present_modes
        .iter()
        .cloned()
        .find(|&mode| mode == vk::PresentModeKHR::MAILBOX)
        .unwrap_or(vk::PresentModeKHR::FIFO);
    let image_count = surface_caps.min_image_count + 1;
    let image_count = if surface_caps.max_image_count > 0 && image_count > surface_caps.max_image_count {
        surface_caps.max_image_count
    } else {
        image_count
    };
    let swapchain_create_info = vk::SwapchainCreateInfoKHR::builder()
        .surface(surface)
        .min_image_count(image_count)
        .image_format(surface_format.format)
        .image_color_space(surface_format.color_space)
        .image_extent(surface_caps.current_extent)
        .image_array_layers(1)
        .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(surface_caps.current_transform)
        .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
        .present_mode(present_mode)
        .clipped(true)
        .old_swapchain(vk::SwapchainKHR::null());
    let swapchain = unsafe {
        swapchain_loader.create_swapchain(&swapchain_create_info, None)
            .expect("Failed to create swapchain")
    };
    let swapchain_images = unsafe {
        swapchain_loader.get_swapchain_images(swapchain)
            .expect("Failed to get swapchain images")
    };
    let image_views: Vec<vk::ImageView> = swapchain_images.iter().map(|&image| {
        let create_info = vk::ImageViewCreateInfo::builder()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(surface_format.format)
            .components(vk::ComponentMapping {
                r: vk::ComponentSwizzle::IDENTITY,
                g: vk::ComponentSwizzle::IDENTITY,
                b: vk::ComponentSwizzle::IDENTITY,
                a: vk::ComponentSwizzle::IDENTITY,
            })
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        unsafe {
            device.create_image_view(&create_info, None)
                .expect("Failed to create image view")
        }
    }).collect();
    let framebuffers: Vec<vk::Framebuffer> = image_views.iter().map(|&view| {
        let attachments = [view];
        let framebuffer_info = vk::FramebufferCreateInfo::builder()
            .render_pass(render_pass)
            .attachments(&attachments)
            .width(surface_caps.current_extent.width)
            .height(surface_caps.current_extent.height)
            .layers(1);
        unsafe {
            device.create_framebuffer(&framebuffer_info, None)
                .expect("Failed to create framebuffer")
        }
    }).collect();
    // Command buffers
    unsafe { device.reset_command_pool(command_pool, vk::CommandPoolResetFlags::empty()).unwrap(); }
    let command_buffer_allocate_info = vk::CommandBufferAllocateInfo::builder()
        .command_pool(command_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(framebuffers.len() as u32);
    let command_buffers = unsafe {
        device.allocate_command_buffers(&command_buffer_allocate_info)
            .expect("Failed to allocate command buffers")
    };
    for (i, &command_buffer) in command_buffers.iter().enumerate() {
        let begin_info = vk::CommandBufferBeginInfo::builder();
        unsafe {
            device.begin_command_buffer(command_buffer, &begin_info)
                .expect("Failed to begin command buffer");
            let clear_values = [vk::ClearValue {
                color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] },
            }];
            let render_pass_info = vk::RenderPassBeginInfo::builder()
                .render_pass(render_pass)
                .framebuffer(framebuffers[i])
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: surface_caps.current_extent,
                })
                .clear_values(&clear_values);
            device.cmd_begin_render_pass(command_buffer, &render_pass_info, vk::SubpassContents::INLINE);
            device.cmd_bind_pipeline(command_buffer, vk::PipelineBindPoint::GRAPHICS, graphics_pipeline);
            device.cmd_draw(command_buffer, 3, 1, 0, 0);
            device.cmd_end_render_pass(command_buffer);
            device.end_command_buffer(command_buffer)
                .expect("Failed to end command buffer");
        }
    }
    (swapchain, image_views, framebuffers, command_buffers, surface_caps.current_extent)
}

fn main() {
    // Initialize GLFW
    let mut glfw = glfw::init(glfw::fail_on_errors).unwrap();
    glfw.window_hint(glfw::WindowHint::ClientApi(glfw::ClientApiHint::NoApi));
    let (mut window, events) = glfw.create_window(800, 600, "Vulkan Triangle", glfw::WindowMode::Windowed)
        .expect("Failed to create GLFW window.");
    window.set_key_polling(true);
    window.set_close_polling(true);

    // Vulkan: Entry and Instance
    let entry = unsafe { Entry::load().unwrap() };
    let app_name = CString::new("VulkanTriangle").unwrap();
    let app_info = vk::ApplicationInfo::builder()
        .application_name(&app_name)
        .application_version(0)
        .engine_name(&app_name)
        .engine_version(0)
        .api_version(vk::API_VERSION_1_0);

    // Get required extensions from GLFW
    let required_extensions = glfw.get_required_instance_extensions().expect("Unable to get required instance extensions");
    let cstr_extensions: Vec<CString> = required_extensions.iter().map(|ext| CString::new(ext.as_str()).unwrap()).collect();
    let raw_extensions: Vec<*const i8> = cstr_extensions.iter().map(|ext| ext.as_ptr()).collect();

    let create_info = vk::InstanceCreateInfo::builder()
        .application_info(&app_info)
        .enabled_extension_names(&raw_extensions);

    let instance = unsafe {
        entry.create_instance(&create_info, None)
            .expect("Failed to create Vulkan instance")
    };

    // Create Vulkan surface for the GLFW window
    let mut surface = vk::SurfaceKHR::null();
    let result = window.create_window_surface(
        instance.handle(),
        std::ptr::null(),
        &mut surface,
    );
    if result != vk::Result::SUCCESS {
        panic!("Failed to create Vulkan surface: error code {:?}", result);
    }
    let surface_loader = Surface::new(&entry, &instance);

    // Step 1: Select a physical device and queue family
    let physical_devices = unsafe { instance.enumerate_physical_devices() }
        .expect("Failed to enumerate physical devices");
    let physical_device = *physical_devices.get(0).expect("No Vulkan physical device found");

    // Find a queue family that supports graphics and presentation
    let queue_family_properties = unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
    let mut graphics_queue_family_index = None;
    for (index, info) in queue_family_properties.iter().enumerate() {
        let supports_graphics = info.queue_flags.contains(vk::QueueFlags::GRAPHICS);
        let supports_present = unsafe {
            surface_loader.get_physical_device_surface_support(physical_device, index as u32, surface)
                .unwrap_or(false)
        };
        if supports_graphics && supports_present {
            graphics_queue_family_index = Some(index as u32);
            break;
        }
    }
    let graphics_queue_family_index = graphics_queue_family_index.expect("No suitable queue family found");

    // Step 2: Create logical device and graphics queue (with swapchain extension)
    let queue_priorities = [1.0f32];
    let queue_info = vk::DeviceQueueCreateInfo::builder()
        .queue_family_index(graphics_queue_family_index)
        .queue_priorities(&queue_priorities);
    let device_extensions = [ash::extensions::khr::Swapchain::name().as_ptr()];
    let device_create_info = vk::DeviceCreateInfo::builder()
        .queue_create_infos(std::slice::from_ref(&queue_info))
        .enabled_extension_names(&device_extensions);
    let device = unsafe {
        instance.create_device(physical_device, &device_create_info, None)
            .expect("Failed to create logical device")
    };
    let graphics_queue = unsafe { device.get_device_queue(graphics_queue_family_index, 0) };

    // Step 3: Create swapchain
    use ash::extensions::khr::Swapchain;
    let swapchain_loader = Swapchain::new(&instance, &device);
    let surface_caps = unsafe {
        surface_loader.get_physical_device_surface_capabilities(physical_device, surface)
            .expect("Failed to get surface capabilities")
    };
    let surface_formats = unsafe {
        surface_loader.get_physical_device_surface_formats(physical_device, surface)
            .expect("Failed to get surface formats")
    };
    let surface_format = surface_formats
        .iter()
        .find(|sf| sf.format == vk::Format::B8G8R8A8_SRGB)
        .cloned()
        .unwrap_or(surface_formats[0]);
    let present_modes = unsafe {
        surface_loader.get_physical_device_surface_present_modes(physical_device, surface)
            .expect("Failed to get present modes")
    };
    let present_mode = present_modes
        .iter()
        .cloned()
        .find(|&mode| mode == vk::PresentModeKHR::MAILBOX)
        .unwrap_or(vk::PresentModeKHR::FIFO);
    let image_count = surface_caps.min_image_count + 1;
    let image_count = if surface_caps.max_image_count > 0 && image_count > surface_caps.max_image_count {
        surface_caps.max_image_count
    } else {
        image_count
    };
    let swapchain_create_info = vk::SwapchainCreateInfoKHR::builder()
        .surface(surface)
        .min_image_count(image_count)
        .image_format(surface_format.format)
        .image_color_space(surface_format.color_space)
        .image_extent(surface_caps.current_extent)
        .image_array_layers(1)
        .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(surface_caps.current_transform)
        .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
        .present_mode(present_mode)
        .clipped(true)
        .old_swapchain(vk::SwapchainKHR::null());
    let mut swapchain = unsafe {
        swapchain_loader.create_swapchain(&swapchain_create_info, None)
            .expect("Failed to create swapchain")
    };
    let swapchain_images = unsafe {
        swapchain_loader.get_swapchain_images(swapchain)
            .expect("Failed to get swapchain images")
    };

    // Step 4: Create image views for swapchain images
    let mut image_views: Vec<vk::ImageView> = swapchain_images.iter().map(|&image| {
        let create_info = vk::ImageViewCreateInfo::builder()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(surface_format.format)
            .components(vk::ComponentMapping {
                r: vk::ComponentSwizzle::IDENTITY,
                g: vk::ComponentSwizzle::IDENTITY,
                b: vk::ComponentSwizzle::IDENTITY,
                a: vk::ComponentSwizzle::IDENTITY,
            })
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        unsafe {
            device.create_image_view(&create_info, None)
                .expect("Failed to create image view")
        }
    }).collect();

    // Step 5: Create a simple render pass
    let color_attachment = vk::AttachmentDescription::builder()
        .format(surface_format.format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .final_layout(vk::ImageLayout::PRESENT_SRC_KHR);
    let color_attachment_ref = vk::AttachmentReference::builder()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
    let subpass = vk::SubpassDescription::builder()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(std::slice::from_ref(&color_attachment_ref));
    let render_pass_info = vk::RenderPassCreateInfo::builder()
        .attachments(std::slice::from_ref(&color_attachment))
        .subpasses(std::slice::from_ref(&subpass));
    let render_pass = unsafe {
        device.create_render_pass(&render_pass_info, None)
            .expect("Failed to create render pass")
    };

    // Step 6: Create framebuffers for each swapchain image view
    let mut framebuffers: Vec<vk::Framebuffer> = image_views.iter().map(|&view| {
        let attachments = [view];
        let framebuffer_info = vk::FramebufferCreateInfo::builder()
            .render_pass(render_pass)
            .attachments(&attachments)
            .width(surface_caps.current_extent.width)
            .height(surface_caps.current_extent.height)
            .layers(1);
        unsafe {
            device.create_framebuffer(&framebuffer_info, None)
                .expect("Failed to create framebuffer")
        }
    }).collect();

    // Step 7: (Stub) Pipeline creation would go here (vertex/frag shaders, pipeline layout, etc.)
    // For a minimal triangle, you would load SPIR-V shaders and create a graphics pipeline.
    // This step is omitted here for brevity, but can be added if you want to see a full example.

    // Step 8: Load SPIR-V shaders and create shader modules
    use std::fs::File;
    use std::io::Read;
    fn read_spv(path: &str) -> Vec<u32> {
        let mut file = File::open(path).expect("Failed to open shader file");
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).expect("Failed to read shader file");
        ash::util::read_spv(&mut std::io::Cursor::new(bytes)).expect("Failed to parse SPIR-V")
    }
    let vert_shader_code = read_spv("target/shaders/vert.spv");
    let frag_shader_code = read_spv("target/shaders/frag.spv");
    let vert_shader_module = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::builder().code(&vert_shader_code), None)
            .expect("Failed to create vertex shader module")
    };
    let frag_shader_module = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::builder().code(&frag_shader_code), None)
            .expect("Failed to create fragment shader module")
    };

    // Step 9: Create pipeline layout
    let pipeline_layout_info = vk::PipelineLayoutCreateInfo::builder();
    let pipeline_layout = unsafe {
        device.create_pipeline_layout(&pipeline_layout_info, None)
            .expect("Failed to create pipeline layout")
    };

    // Step 10: Create graphics pipeline (minimal, no vertex input)
    let entry_point = std::ffi::CString::new("main").unwrap();
    let shader_stages = [
        vk::PipelineShaderStageCreateInfo::builder()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_shader_module)
            .name(&entry_point)
            .build(),
        vk::PipelineShaderStageCreateInfo::builder()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_shader_module)
            .name(&entry_point)
            .build(),
    ];
    let vertex_input_info = vk::PipelineVertexInputStateCreateInfo::builder();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::builder()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
        .primitive_restart_enable(false);
    let viewport = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: surface_caps.current_extent.width as f32,
        height: surface_caps.current_extent.height as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: surface_caps.current_extent,
    };
    let viewport_state = vk::PipelineViewportStateCreateInfo::builder()
        .viewports(std::slice::from_ref(&viewport))
        .scissors(std::slice::from_ref(&scissor));
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::builder()
        .depth_clamp_enable(false)
        .rasterizer_discard_enable(false)
        .polygon_mode(vk::PolygonMode::FILL)
        .line_width(1.0)
        .cull_mode(vk::CullModeFlags::BACK)
        .front_face(vk::FrontFace::CLOCKWISE)
        .depth_bias_enable(false);
    let multisampling = vk::PipelineMultisampleStateCreateInfo::builder()
        .sample_shading_enable(false)
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let color_blend_attachment = vk::PipelineColorBlendAttachmentState {
        color_write_mask: vk::ColorComponentFlags::R | vk::ColorComponentFlags::G | vk::ColorComponentFlags::B | vk::ColorComponentFlags::A,
        blend_enable: vk::FALSE,
        src_color_blend_factor: vk::BlendFactor::ONE,
        dst_color_blend_factor: vk::BlendFactor::ZERO,
        color_blend_op: vk::BlendOp::ADD,
        src_alpha_blend_factor: vk::BlendFactor::ONE,
        dst_alpha_blend_factor: vk::BlendFactor::ZERO,
        alpha_blend_op: vk::BlendOp::ADD,
        ..Default::default()
    };
    let color_blending = vk::PipelineColorBlendStateCreateInfo::builder()
        .attachments(std::slice::from_ref(&color_blend_attachment));
    let pipeline_info = vk::GraphicsPipelineCreateInfo::builder()
        .stages(&shader_stages)
        .vertex_input_state(&vertex_input_info)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .color_blend_state(&color_blending)
        .layout(pipeline_layout)
        .render_pass(render_pass)
        .subpass(0);
    let graphics_pipeline = unsafe {
        device.create_graphics_pipelines(vk::PipelineCache::null(), std::slice::from_ref(&pipeline_info), None)
            .expect("Failed to create graphics pipeline")[0]
    };

    // Step 11: Create command pool and allocate command buffers
    let command_pool_info = vk::CommandPoolCreateInfo::builder()
        .queue_family_index(graphics_queue_family_index)
        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
    let command_pool = unsafe {
        device.create_command_pool(&command_pool_info, None)
            .expect("Failed to create command pool")
    };
    let command_buffer_allocate_info = vk::CommandBufferAllocateInfo::builder()
        .command_pool(command_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(framebuffers.len() as u32);
    let mut command_buffers = unsafe {
        device.allocate_command_buffers(&command_buffer_allocate_info)
            .expect("Failed to allocate command buffers")
    };

    // Step 12: Record command buffers
    for (i, &command_buffer) in command_buffers.iter().enumerate() {
        let begin_info = vk::CommandBufferBeginInfo::builder();
        unsafe {
            device.begin_command_buffer(command_buffer, &begin_info)
                .expect("Failed to begin command buffer");
            let clear_values = [vk::ClearValue {
                color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] },
            }];
            let render_pass_info = vk::RenderPassBeginInfo::builder()
                .render_pass(render_pass)
                .framebuffer(framebuffers[i])
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: surface_caps.current_extent,
                })
                .clear_values(&clear_values);
            device.cmd_begin_render_pass(command_buffer, &render_pass_info, vk::SubpassContents::INLINE);
            device.cmd_bind_pipeline(command_buffer, vk::PipelineBindPoint::GRAPHICS, graphics_pipeline);
            device.cmd_draw(command_buffer, 3, 1, 0, 0);
            device.cmd_end_render_pass(command_buffer);
            device.end_command_buffer(command_buffer)
                .expect("Failed to end command buffer");
        }
    }

    // Step 13: Create synchronization objects
    let image_available_semaphores: Vec<vk::Semaphore> = (0..framebuffers.len())
        .map(|_| {
            let info = vk::SemaphoreCreateInfo::default();
            unsafe { device.create_semaphore(&info, None).expect("Failed to create semaphore") }
        })
        .collect();
    let render_finished_semaphores: Vec<vk::Semaphore> = (0..framebuffers.len())
        .map(|_| {
            let info = vk::SemaphoreCreateInfo::default();
            unsafe { device.create_semaphore(&info, None).expect("Failed to create semaphore") }
        })
        .collect();
    let in_flight_fences: Vec<vk::Fence> = (0..framebuffers.len())
        .map(|_| {
            let info = vk::FenceCreateInfo::builder().flags(vk::FenceCreateFlags::SIGNALED);
            unsafe { device.create_fence(&info, None).expect("Failed to create fence") }
        })
        .collect();

    // Step 14: Main rendering loop
    let mut current_frame = 0;
    while !window.should_close() {
        glfw.poll_events();
        let mut framebuffer_resized = false;
        for (_, event) in glfw::flush_messages(&events) {
            match event {
                WindowEvent::Key(Key::Escape, _, Action::Press, _) => window.set_should_close(true),
                WindowEvent::FramebufferSize(_, _) => framebuffer_resized = true,
                _ => {}
            }
        }

        let mut need_recreate = framebuffer_resized;
        let image_index = unsafe {
            device.wait_for_fences(&[in_flight_fences[current_frame]], true, std::u64::MAX).unwrap();
            device.reset_fences(&[in_flight_fences[current_frame]]).unwrap();
            match swapchain_loader.acquire_next_image(
                swapchain,
                std::u64::MAX,
                image_available_semaphores[current_frame],
                vk::Fence::null(),
            ) {
                Ok((idx, _)) => idx as usize,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    continue;
                },
                Err(e) => panic!("Failed to acquire swapchain image: {:?}", e),
            }
        };

        let wait_semaphores = [image_available_semaphores[current_frame]];
        let signal_semaphores = [render_finished_semaphores[current_frame]];
        let submit_info = vk::SubmitInfo::builder()
            .wait_semaphores(&wait_semaphores)
            .wait_dst_stage_mask(&[vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT]);
        let command_buffers_to_submit = [command_buffers[image_index]];
        let submit_info = submit_info
            .command_buffers(&command_buffers_to_submit)
            .signal_semaphores(&signal_semaphores);

        unsafe {
            device.queue_submit(
                graphics_queue,
                &[submit_info.build()],
                in_flight_fences[current_frame],
            ).expect("Failed to submit draw command buffer");
        }

        let swapchains = [swapchain];
        let image_indices = [image_index as u32];
        let present_info = vk::PresentInfoKHR::builder()
            .wait_semaphores(&signal_semaphores)
            .swapchains(&swapchains)
            .image_indices(&image_indices);
        let present_result = unsafe {
            swapchain_loader.queue_present(graphics_queue, &present_info)
        };
        match present_result {
            Ok(_) => {},
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) | Err(vk::Result::SUBOPTIMAL_KHR) => {
                need_recreate = true;
            },
            Err(e) => panic!("Failed to present swapchain image: {:?}", e),
        }

        if need_recreate {
            // Destroy old framebuffers and image views
            unsafe {
                for &fb in &framebuffers {
                    device.destroy_framebuffer(fb, None);
                }
                for &view in &image_views {
                    device.destroy_image_view(view, None);
                }
                swapchain_loader.destroy_swapchain(swapchain, None);
            }
            let (new_swapchain, new_image_views, new_framebuffers, new_command_buffers, _new_extent) = recreate_swapchain(
                &device,
                &surface_loader,
                &swapchain_loader,
                physical_device,
                surface,
                render_pass,
                pipeline_layout,
                graphics_pipeline,
                command_pool,
                &mut window,
            );
            swapchain = new_swapchain;
            image_views = new_image_views;
            framebuffers = new_framebuffers;
            command_buffers = new_command_buffers;
            // Optionally update viewport/scissor if you use dynamic state
            // surface_caps.current_extent = new_extent; // if you store it
            continue;
        }

        current_frame = (current_frame + 1) % framebuffers.len();
    }

    // Cleanup Vulkan
    unsafe {
        for &fence in &in_flight_fences {
            device.destroy_fence(fence, None);
        }
        for &sem in &image_available_semaphores {
            device.destroy_semaphore(sem, None);
        }
        for &sem in &render_finished_semaphores {
            device.destroy_semaphore(sem, None);
        }
        device.destroy_command_pool(command_pool, None);
        for &fb in &framebuffers {
            device.destroy_framebuffer(fb, None);
        }
        device.destroy_pipeline(graphics_pipeline, None);
        device.destroy_pipeline_layout(pipeline_layout, None);
        device.destroy_shader_module(vert_shader_module, None);
        device.destroy_shader_module(frag_shader_module, None);
        device.destroy_render_pass(render_pass, None);
        for &view in &image_views {
            device.destroy_image_view(view, None);
        }
        device.destroy_device(None);
        surface_loader.destroy_surface(surface, None);
        instance.destroy_instance(None);
    }
}
