/**
 * @fileoverview WebGL utility functions for NextClarity
 * Contains all WebGL-related helper functions for shader compilation,
 * program creation, context management, and GPU forcing.
 * @version 3.0.0 — MAX GPU
 */

'use strict';

/**
 * WebGL Utilities namespace
 * @namespace
 */
const WebGLUtils = {
    // ==================== GPU FORCING ====================

    /**
     * Force discrete GPU activation on dual-GPU systems.
     * Creates a temporary high-resolution canvas with WebGL context
     * using powerPreference='high-performance' to wake up the discrete GPU
     * before any other WebGL contexts are created.
     * This is critical on laptops where the browser may default to
     * integrated graphics (Intel UHD, etc.) instead of the discrete
     * GPU (NVIDIA, AMD) for content script contexts.
     * @returns {{renderer: string, vendor: string, isDiscrete: boolean}}
     */
    forceDiscreteGPU() {
        let renderer = 'Unknown';
        let vendor = 'Unknown';
        let isDiscrete = false;

        try {
            // Create a probe canvas large enough to trigger GPU switching
            // Some browsers switch to discrete GPU only when canvas exceeds a threshold
            const probeCanvas = document.createElement('canvas');
            probeCanvas.width = 256;
            probeCanvas.height = 256;

            // Request WebGL2 first with maximum GPU preference
            const probeOptions = {
                alpha: false,
                antialias: false,
                depth: false,
                stencil: false,
                preserveDrawingBuffer: false,
                powerPreference: 'high-performance',
                failIfMajorPerformanceCaveat: false,
                desynchronized: true
            };

            let probeGL = probeCanvas.getContext('webgl2', probeOptions) ||
                          probeCanvas.getContext('webgl', probeOptions);

            if (probeGL) {
                // Query GPU renderer info
                const debugExt = probeGL.getExtension('WEBGL_debug_renderer_info');
                if (debugExt) {
                    renderer = probeGL.getParameter(debugExt.UNMASKED_RENDERER_WEBGL) || 'Unknown';
                    vendor = probeGL.getParameter(debugExt.UNMASKED_VENDOR_WEBGL) || 'Unknown';

                    // Detect discrete GPU from renderer string
                    const rLower = renderer.toLowerCase();
                    isDiscrete = rLower.includes('nvidia') ||
                                 rLower.includes('geforce') ||
                                 rLower.includes('radeon') ||
                                 rLower.includes('amd') ||
                                 rLower.includes('r9 ') ||
                                 rLower.includes('rx ') ||
                                 rLower.includes('rtx') ||
                                 rLower.includes('gtx') ||
                                 rLower.includes('quadro') ||
                                 rLower.includes('firegl') ||
                                 rLower.includes('firepro');

                    console.log('[Anime4K] GPU Force Probe — Renderer:', renderer);
                    console.log('[Anime4K] GPU Force Probe — Vendor:', vendor);
                    console.log('[Anime4K] GPU Force Probe — Is Discrete:', isDiscrete);

                    // If we're on integrated, try harder — create another context
                    // with even more aggressive options (some browsers need this)
                    if (!isDiscrete) {
                        const forceCanvas = document.createElement('canvas');
                        forceCanvas.width = 512;
                        forceCanvas.height = 512;
                        const forceOptions = {
                            alpha: true,
                            antialias: true,
                            depth: true,
                            stencil: false,
                            preserveDrawingBuffer: true,
                            powerPreference: 'high-performance',
                            failIfMajorPerformanceCaveat: false,
                            desynchronized: false
                        };
                        const forceGL = forceCanvas.getContext('webgl2', forceOptions) ||
                                       forceCanvas.getContext('webgl', forceOptions);
                        if (forceGL) {
                            const fDebugExt = forceGL.getExtension('WEBGL_debug_renderer_info');
                            if (fDebugExt) {
                                const fRenderer = forceGL.getParameter(fDebugExt.UNMASKED_RENDERER_WEBGL) || '';
                                console.log('[Anime4K] GPU Force Probe (2nd attempt) — Renderer:', fRenderer);
                                if (fRenderer !== renderer) {
                                    renderer = fRenderer;
                                    vendor = forceGL.getParameter(fDebugExt.UNMASKED_VENDOR_WEBGL) || vendor;
                                    const fLower = fRenderer.toLowerCase();
                                    isDiscrete = fLower.includes('nvidia') ||
                                                 fLower.includes('geforce') ||
                                                 fLower.includes('radeon') ||
                                                 fLower.includes('amd') ||
                                                 fLower.includes('rtx') ||
                                                 fLower.includes('gtx');
                                    console.log('[Anime4K] GPU Force Probe — Switched to:', fRenderer);
                                }
                            }
                            // Immediately lose this context to free resources
                            const loseExt = forceGL.getExtension('WEBGL_lose_context');
                            if (loseExt) loseExt.loseContext();
                        }
                    }
                }

                // Lose the probe context to free GPU resources
                const loseExt = probeGL.getExtension('WEBGL_lose_context');
                if (loseExt) loseExt.loseContext();
            }
        } catch (e) {
            console.warn('[Anime4K] GPU force probe error:', e);
        }

        return { renderer, vendor, isDiscrete };
    },

    /**
     * Creates and compiles a WebGL shader
     * @param {WebGLRenderingContext} gl - WebGL context
     * @param {number} type - Shader type (gl.VERTEX_SHADER or gl.FRAGMENT_SHADER)
     * @param {string} source - GLSL source code
     * @returns {WebGLShader|null} Compiled shader or null on failure
     */
    createShader(gl, type, source) {
        const shader = gl.createShader(type);
        gl.shaderSource(shader, source);
        gl.compileShader(shader);

        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
            console.error('[Anime4K] Shader compile error:', gl.getShaderInfoLog(shader));
            gl.deleteShader(shader);
            return null;
        }
        return shader;
    },

    /**
     * Creates a WebGL program from vertex and fragment shader sources
     * @param {WebGLRenderingContext} gl - WebGL context
     * @param {string} vsSource - Vertex shader source
     * @param {string} fsSource - Fragment shader source
     * @returns {Object|null} Object containing program and shader handles, or null on failure
     */
    createProgram(gl, vsSource, fsSource) {
        const vs = this.createShader(gl, gl.VERTEX_SHADER, vsSource);
        const fs = this.createShader(gl, gl.FRAGMENT_SHADER, fsSource);

        if (!vs || !fs) return null;

        const program = gl.createProgram();
        gl.attachShader(program, vs);
        gl.attachShader(program, fs);
        gl.linkProgram(program);

        if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
            console.error('[Anime4K] Program link error:', gl.getProgramInfoLog(program));
            try {
                gl.deleteShader(vs);
                gl.deleteShader(fs);
            } catch (e) {
                // Ignore cleanup errors
            }
            return null;
        }

        return { program, vs, fs };
    },

    /**
     * Gets WebGL context with GPU-forcing options
     * @param {HTMLCanvasElement} canvas - Canvas element
     * @param {boolean} preferWebGL2 - Whether to prefer WebGL2
     * @returns {Object} Object containing gl context and isWebGL2 flag
     */
    getContext(canvas, preferWebGL2 = true) {
        // Maximum GPU forcing context options
        const options = window.Anime4KConfig?.WEBGL_CONSTANTS?.CONTEXT_OPTIONS || {
            alpha: false,
            antialias: false,
            depth: false,
            stencil: false,
            preserveDrawingBuffer: false,
            powerPreference: 'high-performance',
            failIfMajorPerformanceCaveat: false,
            desynchronized: true
        };

        let gl = null;
        let isWebGL2 = false;

        if (preferWebGL2) {
            gl = canvas.getContext('webgl2', options);
            if (gl) {
                isWebGL2 = true;
                console.log('[Anime4K] Using WebGL2 context (MAX GPU mode)');
            }
        }

        if (!gl) {
            gl = canvas.getContext('webgl', options);
            console.log('[Anime4K] Using WebGL1 context (MAX GPU mode)');
        }

        return { gl, isWebGL2 };
    },

    /**
     * Sets up WebGL2 extensions — enables ALL available GPU features
     * @param {WebGL2RenderingContext} gl - WebGL2 context
     * @returns {Object|null} Object containing extension references
     */
    setupWebGL2Extensions(gl) {
        try {
            const extensions = {
                anisotropic: gl.getExtension('EXT_texture_filter_anisotropic'),
                textureFloat: gl.getExtension('OES_texture_float'),
                textureHalf: gl.getExtension('OES_texture_half_float'),
                textureFloatLinear: gl.getExtension('OES_texture_float_linear'),
                textureHalfFloatLinear: gl.getExtension('OES_texture_half_float_linear'),
                colorBufferFloat: gl.getExtension('EXT_color_buffer_float'),
                colorBufferHalf: gl.getExtension('EXT_color_buffer_half_float'),
                instanced: gl.getExtension('ANGLE_instanced_arrays'),
                debug: gl.getExtension('WEBGL_debug_renderer_info'),
                // Additional GPU-maximizing extensions
                drawBuffers: gl.getExtension('WEBGL_draw_buffers'),
                depthTexture: gl.getExtension('WEBGL_depth_texture'),
                vertexArrayObject: gl.getExtension('OES_vertex_array_object'),
                elementIndexUint: gl.getExtension('OES_element_index_uint'),
                textureRG: gl.getExtension('EXT_texture_rg'),
                // WebGL2-specific
                disjointTimerQuery: gl.getExtension('EXT_disjoint_timer_query_webgl2'),
                parallelShaderCompile: gl.getExtension('KHR_parallel_shader_compile'),
                // Compressed texture support (reduces bus bandwidth)
                s3tc: gl.getExtension('WEBGL_compressed_texture_s3tc'),
                s3tcSRGB: gl.getExtension('WEBGL_compressed_texture_s3tc_srgb'),
                etc: gl.getExtension('WEBGL_compressed_texture_etc'),
                astc: gl.getExtension('WEBGL_compressed_texture_astc'),
                pvrtc: gl.getExtension('WEBGL_compressed_texture_pvrtc'),
                // Float rendering for multi-pass FBO pipeline
                floatBlend: gl.getExtension('EXT_float_blend')
            };

            // Apply GPU quality hints — force maximum quality
            try {
                gl.hint(gl.FRAGMENT_SHADER_DERIVATIVE_HINT, gl.NICEST);
                gl.hint(gl.GENERATE_MIPMAP_HINT, gl.NICEST);
            } catch (e) {
                // Some implementations don't support these hints
            }

            // Log anisotropic filtering capability
            if (extensions.anisotropic) {
                try {
                    const maxAniso = gl.getParameter(extensions.anisotropic.MAX_TEXTURE_MAX_ANISOTROPY_EXT);
                    console.log('[Anime4K] Anisotropic filtering available (max:', maxAniso, ')');
                } catch (e) {
                    console.warn('[Anime4K] Could not query anisotropic max:', e);
                }
            }

            // Log GPU info if available
            if (extensions.debug) {
                try {
                    const renderer = gl.getParameter(extensions.debug.UNMASKED_RENDERER_WEBGL);
                    const vendor = gl.getParameter(extensions.debug.UNMASKED_VENDOR_WEBGL);
                    console.log('[Anime4K] GPU:', vendor, '|', renderer);
                } catch (e) {
                    console.warn('[Anime4K] Could not query GPU info:', e);
                }
            }

            // Log maximum capabilities
            try {
                const maxTexSize = gl.getParameter(gl.MAX_TEXTURE_SIZE);
                const maxRenderbufferSize = gl.getParameter(gl.MAX_RENDERBUFFER_SIZE);
                const maxViewportDims = gl.getParameter(gl.MAX_VIEWPORT_DIMS);
                const maxTextureUnits = gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS);
                const maxVertexUniforms = gl.getParameter(gl.MAX_VERTEX_UNIFORM_VECTORS);
                const maxFragmentUniforms = gl.getParameter(gl.MAX_FRAGMENT_UNIFORM_VECTORS);
                const maxVaryings = gl.getParameter(gl.MAX_VARYING_VECTORS);
                console.log('[Anime4K] GPU Caps — MaxTex:', maxTexSize,
                    'MaxRB:', maxRenderbufferSize,
                    'MaxViewport:', maxViewportDims,
                    'TexUnits:', maxTextureUnits,
                    'FragUniforms:', maxFragmentUniforms,
                    'Varyings:', maxVaryings);
            } catch (e) {
                // Some parameters may not be available
            }

            // Log FBO support for multi-pass pipeline
            if (extensions.colorBufferFloat) {
                console.log('[Anime4K] Float FBO support: YES (multi-pass pipeline enabled)');
            } else if (extensions.colorBufferHalf) {
                console.log('[Anime4K] Half-float FBO support: YES (multi-pass pipeline enabled)');
            } else {
                console.log('[Anime4K] Float FBO support: NO (fallback to RGBA8)');
            }

            // Log parallel shader compile
            if (extensions.parallelShaderCompile) {
                console.log('[Anime4K] Parallel shader compile: AVAILABLE');
            }

            return extensions;
        } catch (e) {
            console.warn('[Anime4K] WebGL2 extension setup error:', e);
            return null;
        }
    },

    /**
     * Applies anisotropic filtering to currently bound texture
     * @param {WebGLRenderingContext} gl - WebGL context
     * @param {Object} extensions - Extensions object from setupWebGL2Extensions
     * @param {number} maxLevel - Maximum anisotropy level (default 16)
     */
    applyAnisotropicFiltering(gl, extensions, maxLevel = 16) {
        if (!extensions?.anisotropic) return;

        try {
            const maxAniso = gl.getParameter(extensions.anisotropic.MAX_TEXTURE_MAX_ANISOTROPY_EXT);
            gl.texParameterf(
                gl.TEXTURE_2D,
                extensions.anisotropic.TEXTURE_MAX_ANISOTROPY_EXT,
                Math.min(maxAniso, maxLevel)
            );
            console.log('[Anime4K] Applied anisotropic filtering (max:', Math.min(maxAniso, maxLevel), ')');
        } catch (e) {
            console.warn('[Anime4K] Could not apply anisotropic filtering:', e);
        }
    },

    /**
     * Creates and configures position buffer
     * @param {WebGLRenderingContext} gl - WebGL context
     * @returns {WebGLBuffer} Position buffer
     */
    createPositionBuffer(gl) {
        const buffer = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
            -1, -1,
            1, -1,
            -1, 1,
            1, 1
        ]), gl.STATIC_DRAW);
        return buffer;
    },

    /**
     * Creates and configures texture coordinate buffer
     * @param {WebGLRenderingContext} gl - WebGL context
     * @returns {WebGLBuffer} Texture coordinate buffer
     */
    createTexCoordBuffer(gl) {
        const buffer = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
            0, 1,
            1, 1,
            0, 0,
            1, 0
        ]), gl.STATIC_DRAW);
        return buffer;
    },

    /**
     * Creates and configures a texture for video frames with GPU-optimized settings
     * @param {WebGLRenderingContext} gl - WebGL context
     * @returns {WebGLTexture} Configured texture
     */
    createVideoTexture(gl) {
        const texture = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, texture);

        // GPU-optimized texture parameters
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

        // Optimize pixel store for video upload speed
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);   // 4-byte alignment (fastest for RGBA)
        // UNPACK_ROW_LENGTH / UNPACK_SKIP_* are WebGL2-only — guard to avoid INVALID_ENUM on WebGL1
        if (gl.UNPACK_ROW_LENGTH !== undefined) {
            gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 0);   // No padding
            gl.pixelStorei(gl.UNPACK_SKIP_ROWS, 0);
            gl.pixelStorei(gl.UNPACK_SKIP_PIXELS, 0);
        }
        // Don't flip Y — our vertex shader texcoords already account for it
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        // For WebGL2: enable UNPACK_COLORSPACE_CONVERSION_WEBGL = NONE for speed
        if (gl.UNPACK_COLORSPACE_CONVERSION_WEBGL !== undefined) {
            gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
        }

        return texture;
    },

    // ==================== FBO (Framebuffer Object) Support ====================

    /**
     * Creates a framebuffer with attached texture for multi-pass rendering.
     * Uses float textures (RGBA16F) when available for maximum precision,
     * falls back to RGBA8 for compatibility.
     * @param {WebGL2RenderingContext|WebGLRenderingContext} gl - WebGL context
     * @param {number} width - FBO texture width
     * @param {number} height - FBO texture height
     * @param {Object} [extensions] - Extensions from setupWebGL2Extensions
     * @returns {{fbo: WebGLFramebuffer, texture: WebGLTexture, width: number, height: number}|null}
     */
    createFBO(gl, width, height, extensions) {
        try {
            const isWebGL2 = typeof WebGL2RenderingContext !== 'undefined' && gl instanceof WebGL2RenderingContext;

            // Create texture
            const texture = gl.createTexture();
            gl.bindTexture(gl.TEXTURE_2D, texture);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

            // Determine best texture format
            let useFloat = false;
            if (isWebGL2 && extensions?.colorBufferFloat) {
                // RGBA16F float texture — maximum precision for multi-pass
                gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, width, height, 0, gl.RGBA, gl.HALF_FLOAT, null);
                useFloat = true;
                console.log('[Anime4K] FBO created with RGBA16F float texture:', width, 'x', height);
            } else if (isWebGL2) {
                // WebGL2 without float — use RGBA8
                gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
                console.log('[Anime4K] FBO created with RGBA8 texture:', width, 'x', height);
            } else {
                // WebGL1 — use RGBA
                gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
                console.log('[Anime4K] FBO (WebGL1) created with RGBA texture:', width, 'x', height);
            }

            // Apply anisotropic filtering to FBO texture too
            if (extensions?.anisotropic) {
                try {
                    const maxAniso = gl.getParameter(extensions.anisotropic.MAX_TEXTURE_MAX_ANISOTROPY_EXT);
                    gl.texParameterf(
                        gl.TEXTURE_2D,
                        extensions.anisotropic.TEXTURE_MAX_ANISOTROPY_EXT,
                        Math.min(maxAniso, 16)
                    );
                } catch (e) { }
            }

            // Create framebuffer
            const fbo = gl.createFramebuffer();
            gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
            gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);

            // Check framebuffer completeness
            const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
            if (status !== gl.FRAMEBUFFER_COMPLETE) {
                console.warn('[Anime4K] FBO incomplete (status:', status, ') — falling back to direct render');
                gl.bindFramebuffer(gl.FRAMEBUFFER, null);
                gl.deleteTexture(texture);
                gl.deleteFramebuffer(fbo);
                return null;
            }

            gl.bindFramebuffer(gl.FRAMEBUFFER, null);

            return { fbo, texture, width, height, useFloat };
        } catch (e) {
            console.warn('[Anime4K] FBO creation error:', e);
            return null;
        }
    },

    /**
     * Resizes an existing FBO to new dimensions
     * @param {WebGL2RenderingContext|WebGLRenderingContext} gl - WebGL context
     * @param {Object} fboData - FBO data from createFBO
     * @param {number} newWidth - New width
     * @param {number} newHeight - New height
     * @param {Object} [extensions] - Extensions
     * @returns {Object} Updated FBO data (or new FBO if resize fails)
     */
    resizeFBO(gl, fboData, newWidth, newHeight, extensions) {
        if (!fboData) return null;
        if (fboData.width === newWidth && fboData.height === newHeight) return fboData;

        // Clean up old FBO
        try {
            gl.deleteTexture(fboData.texture);
            gl.deleteFramebuffer(fboData.fbo);
        } catch (e) { }

        return this.createFBO(gl, newWidth, newHeight, extensions);
    },

    /**
     * Creates a Pixel Buffer Object (PBO) for async texture uploads (WebGL2 only)
     * PBOs allow the GPU to receive texture data via DMA without blocking the CPU.
     * @param {WebGL2RenderingContext} gl - WebGL2 context
     * @param {number} size - Buffer size in bytes (width * height * 4 for RGBA)
     * @returns {WebGLBuffer|null} PBO buffer or null if not supported
     */
    createPBO(gl, size) {
        try {
            if (typeof WebGL2RenderingContext === 'undefined' || !(gl instanceof WebGL2RenderingContext)) return null;

            const pbo = gl.createBuffer();
            gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, pbo);
            gl.bufferData(gl.PIXEL_UNPACK_BUFFER, size, gl.DYNAMIC_DRAW);
            gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);

            console.log('[Anime4K] PBO created (size:', size, 'bytes)');
            return pbo;
        } catch (e) {
            console.warn('[Anime4K] PBO creation failed:', e);
            return null;
        }
    },

    /**
     * Sets up vertex attributes for rendering — cached attribute locations for speed
     * @param {WebGLRenderingContext} gl - WebGL context
     * @param {WebGLProgram} program - Shader program
     * @param {WebGLBuffer} posBuffer - Position buffer
     * @param {WebGLBuffer} texBuffer - Texture coordinate buffer
     */
    setupAttributes(gl, program, posBuffer, texBuffer) {
        const posLoc = gl.getAttribLocation(program, 'a_position');
        const texLoc = gl.getAttribLocation(program, 'a_texCoord');

        gl.bindBuffer(gl.ARRAY_BUFFER, posBuffer);
        gl.enableVertexAttribArray(posLoc);
        gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);

        gl.bindBuffer(gl.ARRAY_BUFFER, texBuffer);
        gl.enableVertexAttribArray(texLoc);
        gl.vertexAttribPointer(texLoc, 2, gl.FLOAT, false, 0, 0);
    },

    /**
     * Clamps canvas dimensions to GPU texture limits
     * @param {WebGLRenderingContext} gl - WebGL context
     * @param {HTMLCanvasElement} canvas - Canvas element
     * @returns {boolean} True if canvas was resized
     */
    clampToTextureLimit(gl, canvas) {
        try {
            const maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 0;
            if (maxTex > 0 && (canvas.width > maxTex || canvas.height > maxTex)) {
                const scale = Math.min(maxTex / canvas.width, maxTex / canvas.height);
                canvas.width = Math.max(1, Math.floor(canvas.width * scale));
                canvas.height = Math.max(1, Math.floor(canvas.height * scale));
                console.warn('[Anime4K] Clamped to MAX_TEXTURE_SIZE:', maxTex, '->', canvas.width, 'x', canvas.height);
                return true;
            }
        } catch (e) {
            // Some environments restrict getParameter
        }
        return false;
    },

    /**
     * Cleans up WebGL resources including FBOs
     * @param {WebGLRenderingContext} gl - WebGL context
     * @param {Object} resources - Object containing resources to clean up
     */
    cleanup(gl, resources) {
        if (!gl) return;

        try {
            if (resources.posBuffer) gl.deleteBuffer(resources.posBuffer);
        } catch (e) { }

        try {
            if (resources.texBuffer) gl.deleteBuffer(resources.texBuffer);
        } catch (e) { }

        try {
            if (resources.texture) gl.deleteTexture(resources.texture);
        } catch (e) { }

        try {
            if (resources.program) gl.deleteProgram(resources.program);
        } catch (e) { }

        try {
            if (resources.vs) gl.deleteShader(resources.vs);
        } catch (e) { }

        try {
            if (resources.fs) gl.deleteShader(resources.fs);
        } catch (e) { }

        // Clean up FBOs
        if (resources.fboA) {
            try { gl.deleteTexture(resources.fboA.texture); } catch (e) { }
            try { gl.deleteFramebuffer(resources.fboA.fbo); } catch (e) { }
        }
        if (resources.fboB) {
            try { gl.deleteTexture(resources.fboB.texture); } catch (e) { }
            try { gl.deleteFramebuffer(resources.fboB.fbo); } catch (e) { }
        }

        // Clean up PBO
        if (resources.pbo) {
            try { gl.deleteBuffer(resources.pbo); } catch (e) { }
        }

        // Lose context to free GPU memory
        try {
            const ext = gl.getExtension('WEBGL_lose_context');
            if (ext) ext.loseContext();
        } catch (e) { }
    }
};

// Make available on window
if (typeof window !== 'undefined') {
    window.WebGLUtils = WebGLUtils;
}

// For worker context
if (typeof self !== 'undefined' && typeof window === 'undefined') {
    self.WebGLUtils = WebGLUtils;
}
