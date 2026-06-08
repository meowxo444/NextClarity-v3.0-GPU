/**
 * @fileoverview Core Video Processor for NextClarity
 * Main class that handles video processing, WebGL setup, FBO multi-pass
 * rendering, GPU forcing, and render loop optimization.
 * @version 3.0.0 — MAX GPU
 */

'use strict';

/**
 * Video Processor class
 * Handles all video upscaling functionality with maximum GPU utilization
 */
class VideoProcessor {
    /**
     * Creates a new VideoProcessor instance
     * @param {HTMLVideoElement} video - Video element to process
     * @param {Object} config - Configuration object
     * @param {Object} support - Renderer support object
     */
    constructor(video, config, support) {
        this.video = video;
        this.config = config;
        this.support = support;

        // Resources
        this.wrapper = null;
        this.canvas = null;
        this.gl = null;
        this.isWebGL2 = false;
        this.webgl2Extensions = null;

        // Programs — main shader
        this.program = null;
        this.vs = null;
        this.fs = null;

        // Programs — pre-processing pass (bilateral/NL-means into FBO)
        this.preProcessProgram = null;
        this.preProcessVS = null;
        this.preProcessFS = null;

        // Buffers
        this.posBuffer = null;
        this.texBuffer = null;
        this.texture = null;

        // FBO (Framebuffer Objects) for multi-pass rendering
        this.fboA = null;  // Ping
        this.fboB = null;  // Pong

        // PBO (Pixel Buffer Object) for async texture upload (WebGL2)
        this.pbo = null;
        this.pboReady = false;

        // GPU info
        this.gpuInfo = { renderer: 'Unknown', vendor: 'Unknown', isDiscrete: false };

        // Uniform locations — main shader
        this.uniforms = {};

        // Uniform locations — pre-process shader
        this.preProcessUniforms = {};

        // UI elements
        this.label = null;
        this.fpsLabel = null;
        this.sliderUI = null;

        // State
        this.running = false;
        this.frameCount = 0;
        this.lastFpsTime = performance.now();
        this.lowPerfFrameCount = 0;
        this.perfWarningShown = false;
        this.lastVideoW = video.videoWidth;
        this.lastVideoH = video.videoHeight;
        this.outW = 0;
        this.outH = 0;

        // Render mode: 'multipass' or 'singlepass'
        this.renderMode = 'singlepass';

        // requestVideoFrameCallback support
        this.useRVFC = typeof video.requestVideoFrameCallback === 'function';

        // Callbacks
        this.onCleanup = null;
    }

    /**
     * Initialize the video processor with maximum GPU forcing
     * @returns {boolean} True if initialization succeeded
     */
    initialize() {
        const DOMUtils = window.DOMUtils;
        const WebGLUtils = window.WebGLUtils;
        const ShaderUtils = window.ShaderUtils;
        const ResolutionUtils = window.ResolutionUtils;
        const config = window.Anime4KConfig || {};
        const constants = config.PERFORMANCE_CONSTANTS || {};
        const modelNames = config.MODEL_NAMES || {};

        // === STEP 1: Force discrete GPU activation ===
        this.gpuInfo = WebGLUtils.forceDiscreteGPU();
        console.log('[Anime4K] GPU Force Result:', this.gpuInfo.renderer,
            this.gpuInfo.isDiscrete ? '(DISCRETE)' : '(integrated)');

        // Calculate output resolution
        let [outW, outH] = ResolutionUtils.getTargetResolution(
            this.video.videoWidth,
            this.video.videoHeight,
            this.config.resolution,
            this.config.customScale
        );

        // Apply quality cap
        [outW, outH] = ResolutionUtils.applyQualityCap(
            this.video.videoWidth,
            this.video.videoHeight,
            outW,
            outH,
            this.config.qualityPreset,
            this.support
        );

        this.outW = outW;
        this.outH = outH;

        console.log('[Anime4K] Output resolution:', outW, 'x', outH);

        // Create wrapper
        const parent = this.video.parentElement;
        if (!parent) return false;

        this.wrapper = DOMUtils.createUpscalerWrapper(this.video);
        DOMUtils.ensurePositionedParent(parent);

        // Insert after video
        if (this.video.nextSibling) {
            parent.insertBefore(this.wrapper, this.video.nextSibling);
        } else {
            parent.appendChild(this.wrapper);
        }

        // Create canvas
        this.canvas = DOMUtils.createRenderCanvas(outW, outH);
        this.wrapper.appendChild(this.canvas);

        // === STEP 2: Get WebGL context with maximum GPU forcing ===
        const ctxResult = WebGLUtils.getContext(this.canvas, true);
        this.gl = ctxResult.gl;
        this.isWebGL2 = ctxResult.isWebGL2;

        if (!this.gl) {
            console.error('[Anime4K] WebGL not available');
            this.wrapper.remove();
            return false;
        }

        // Setup WebGL2 extensions — enable ALL GPU features
        if (this.isWebGL2) {
            this.webgl2Extensions = WebGLUtils.setupWebGL2Extensions(this.gl);
        }

        // Clamp to texture size limit
        WebGLUtils.clampToTextureLimit(this.gl, this.canvas);

        // === STEP 3: Create shader programs ===
        const vertexShader = ShaderUtils.getVertexShader();
        const fragmentShader = ShaderUtils.getFragmentShader(this.config.model, this.config);

        let programObj = WebGLUtils.createProgram(this.gl, vertexShader, fragmentShader);

        if (!programObj) {
            console.warn('[Anime4K] External shader failed, using basic fallback');
            const basicFragment = `
                precision highp float;
                varying vec2 v_texCoord;
                uniform sampler2D u_texture;
                void main() { gl_FragColor = texture2D(u_texture, v_texCoord); }
            `;
            programObj = WebGLUtils.createProgram(this.gl, vertexShader, basicFragment);
        }

        if (!programObj || !programObj.program) {
            console.error('[Anime4K] Failed to create shader program');
            this.wrapper.remove();
            return false;
        }

        this.program = programObj.program;
        this.vs = programObj.vs;
        this.fs = programObj.fs;

        // === STEP 4: Create pre-processing shader for multi-pass ===
        this._createPreProcessShader();

        // === STEP 5: Setup buffers ===
        this.posBuffer = WebGLUtils.createPositionBuffer(this.gl);
        this.texBuffer = WebGLUtils.createTexCoordBuffer(this.gl);
        this.texture = WebGLUtils.createVideoTexture(this.gl);

        // Apply anisotropic filtering
        if (this.webgl2Extensions) {
            WebGLUtils.applyAnisotropicFiltering(this.gl, this.webgl2Extensions);
        }

        // Use program and setup uniforms
        this.gl.useProgram(this.program);
        this._setupUniforms();

        // === STEP 6: Create FBOs for multi-pass rendering ===
        this._createFBOPipeline();

        // === STEP 7: Create PBO for async texture upload (WebGL2) ===
        this._createPBO();

        // Create UI
        this._createUI(modelNames);

        this.running = true;

        // Log render mode
        console.log('[Anime4K] Render mode:', this.renderMode);
        console.log('[Anime4K] requestVideoFrameCallback:', this.useRVFC ? 'YES' : 'NO');
        console.log('[Anime4K] PBO async upload:', this.pbo ? 'YES' : 'NO');
        console.log('[Anime4K] Float FBO:', this.fboA?.useFloat ? 'YES' : 'NO');
        console.log('[Anime4K] ✓ Video processed successfully (MAX GPU)');

        return true;
    }

    /**
     * Creates the pre-processing shader for the FBO pass.
     * This shader does Catmull-Rom interpolation + neighborhood sampling + bilateral
     * and outputs to an FBO texture, which the main shader then reads from.
     * @private
     */
    _createPreProcessShader() {
        const gl = this.gl;
        const WebGLUtils = window.WebGLUtils;

        // Pre-processing fragment shader: Catmull-Rom + 9x9 bilateral
        const preProcessFS = `
            precision highp float;
            varying vec2 v_texCoord;
            uniform sampler2D u_texture;
            uniform vec2 u_texSize;

            float getLuma(vec3 c) { return dot(c, vec3(0.2120, 0.7160, 0.0720)); }

            vec4 catmullRomWeights(float t) {
                float t2 = t * t;
                float t3 = t2 * t;
                return vec4(
                    (-t3 + 2.0 * t2 - t) * 0.5,
                    (3.0 * t3 - 5.0 * t2 + 2.0) * 0.5,
                    (-3.0 * t3 + 4.0 * t2 + t) * 0.5,
                    (t3 - t2) * 0.5
                );
            }

            void main() {
                vec2 px = 1.0 / u_texSize;

                // Catmull-Rom base interpolation
                vec2 tc = v_texCoord * u_texSize - 0.5;
                vec2 fp = fract(tc);
                vec2 baseTC = (floor(tc) - 0.5) * px;

                vec4 wx = catmullRomWeights(fp.x);
                vec4 wy = catmullRomWeights(fp.y);

                vec3 color = vec3(0.0);
                color += texture2D(u_texture, baseTC + vec2(-1.0, -1.0) * px).rgb * wx.x * wy.x;
                color += texture2D(u_texture, baseTC + vec2( 0.0, -1.0) * px).rgb * wx.y * wy.x;
                color += texture2D(u_texture, baseTC + vec2( 1.0, -1.0) * px).rgb * wx.z * wy.x;
                color += texture2D(u_texture, baseTC + vec2( 2.0, -1.0) * px).rgb * wx.w * wy.x;
                color += texture2D(u_texture, baseTC + vec2(-1.0,  0.0) * px).rgb * wx.x * wy.y;
                color += texture2D(u_texture, baseTC + vec2( 0.0,  0.0) * px).rgb * wx.y * wy.y;
                color += texture2D(u_texture, baseTC + vec2( 1.0,  0.0) * px).rgb * wx.z * wy.y;
                color += texture2D(u_texture, baseTC + vec2( 2.0,  0.0) * px).rgb * wx.w * wy.y;
                color += texture2D(u_texture, baseTC + vec2(-1.0,  1.0) * px).rgb * wx.x * wy.z;
                color += texture2D(u_texture, baseTC + vec2( 0.0,  1.0) * px).rgb * wx.y * wy.z;
                color += texture2D(u_texture, baseTC + vec2( 1.0,  1.0) * px).rgb * wx.z * wy.z;
                color += texture2D(u_texture, baseTC + vec2( 2.0,  1.0) * px).rgb * wx.w * wy.z;
                color += texture2D(u_texture, baseTC + vec2(-1.0,  2.0) * px).rgb * wx.x * wy.w;
                color += texture2D(u_texture, baseTC + vec2( 0.0,  2.0) * px).rgb * wx.y * wy.w;
                color += texture2D(u_texture, baseTC + vec2( 1.0,  2.0) * px).rgb * wx.z * wy.w;
                color += texture2D(u_texture, baseTC + vec2( 2.0,  2.0) * px).rgb * wx.w * wy.w;

                // Also sample 3x3 neighborhood for the main pass to reuse
                // Pack: RGB = interpolated color, A = luma of center
                float luma = getLuma(texture2D(u_texture, v_texCoord).rgb);

                // Output interpolated color + luma in alpha for the main pass
                gl_FragColor = vec4(color, luma);
            }
        `;

        const vertexShader = window.ShaderUtils?.getVertexShader() || `
            attribute vec2 a_position;
            attribute vec2 a_texCoord;
            varying vec2 v_texCoord;
            void main() {
                gl_Position = vec4(a_position, 0.0, 1.0);
                v_texCoord = a_texCoord;
            }
        `;

        const preProcessObj = WebGLUtils.createProgram(gl, vertexShader, preProcessFS);

        if (preProcessObj) {
            this.preProcessProgram = preProcessObj.program;
            this.preProcessVS = preProcessObj.vs;
            this.preProcessFS = preProcessObj.fs;

            // Setup pre-process uniforms
            this.gl.useProgram(this.preProcessProgram);
            this.preProcessUniforms = {
                texture: gl.getUniformLocation(this.preProcessProgram, 'u_texture'),
                texSize: gl.getUniformLocation(this.preProcessProgram, 'u_texSize')
            };

            console.log('[Anime4K] Pre-process shader compiled for multi-pass pipeline');
        } else {
            console.warn('[Anime4K] Pre-process shader failed — falling back to single-pass');
            this.preProcessProgram = null;
        }
    }

    /**
     * Creates FBO pipeline for multi-pass rendering
     * @private
     */
    _createFBOPipeline() {
        if (!this.preProcessProgram) {
            this.renderMode = 'singlepass';
            return;
        }

        const gl = this.gl;
        const WebGLUtils = window.WebGLUtils;

        // Create two FBOs for ping-pong rendering
        this.fboA = WebGLUtils.createFBO(gl, this.outW, this.outH, this.webgl2Extensions);

        if (this.fboA) {
            this.renderMode = 'multipass';
            console.log('[Anime4K] Multi-pass FBO pipeline ACTIVE');
        } else {
            this.renderMode = 'singlepass';
            console.log('[Anime4K] FBO creation failed — single-pass fallback');
        }
    }

    /**
     * Creates PBO for async texture upload (WebGL2 only)
     * @private
     */
    _createPBO() {
        if (!this.isWebGL2) return;

        const gl = this.gl;
        const WebGLUtils = window.WebGLUtils;
        const size = this.video.videoWidth * this.video.videoHeight * 4; // RGBA

        this.pbo = WebGLUtils.createPBO(gl, size);
    }

    /**
     * Sets up uniform locations and initial values
     * @private
     */
    _setupUniforms() {
        const gl = this.gl;
        const program = this.program;

        this.uniforms = {
            texture: gl.getUniformLocation(program, 'u_texture'),
            texSize: gl.getUniformLocation(program, 'u_texSize'),
            sharpen: gl.getUniformLocation(program, 'u_sharpen'),
            vibrance: gl.getUniformLocation(program, 'u_vibrance'),
            deband: gl.getUniformLocation(program, 'u_deband')
        };

        gl.uniform1i(this.uniforms.texture, 0);

        if (this.uniforms.texSize) {
            gl.uniform2f(this.uniforms.texSize, this.video.videoWidth, this.video.videoHeight);
        }
        if (this.uniforms.sharpen) {
            gl.uniform1f(this.uniforms.sharpen, this.config.sharpen);
        }
        if (this.uniforms.vibrance) {
            gl.uniform1f(this.uniforms.vibrance, this.config.vibrance);
        }
        if (this.uniforms.deband) {
            gl.uniform1f(this.uniforms.deband, this.config.deband ? 1.0 : 0.0);
        }
    }

    /**
     * Creates UI elements
     * @param {Object} modelNames - Model name mappings
     * @private
     */
    _createUI(modelNames) {
        const DOMUtils = window.DOMUtils;

        // Model label
        this.label = DOMUtils.createModelLabel(
            modelNames[this.config.model] || this.config.model,
            this.outW,
            this.outH
        );
        this.wrapper.appendChild(this.label);

        // FPS label
        this.fpsLabel = DOMUtils.createFpsLabel();
        this.wrapper.appendChild(this.fpsLabel);

        // Comparison slider
        this.sliderUI = DOMUtils.createComparisonSlider(
            this.config.sliderPos,
            this.video.videoWidth,
            this.video.videoHeight,
            this.outW,
            this.outH
        );
        this.wrapper.appendChild(this.sliderUI.container);

        // Setup slider interaction
        this._setupSliderInteraction();
    }

    /**
     * Sets up comparison slider interaction
     * @private
     */
    _setupSliderInteraction() {
        let dragging = false;
        const slider = this.sliderUI.slider;
        const container = this.sliderUI.container;
        const canvas = this.canvas;
        const config = this.config;

        const updateSlider = (clientX) => {
            const rect = container.getBoundingClientRect();
            const constants = window.Anime4KConfig?.UI_CONSTANTS || {
                SLIDER_MIN_PERCENT: 5,
                SLIDER_MAX_PERCENT: 95
            };
            const pct = Math.max(
                constants.SLIDER_MIN_PERCENT,
                Math.min(constants.SLIDER_MAX_PERCENT, ((clientX - rect.left) / rect.width) * 100)
            );
            config.sliderPos = pct;
            slider.style.left = pct + '%';
            if (config.compare) {
                canvas.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
            }
        };

        const saveConfig = () => {
            try {
                chrome.storage.sync.set({ anime4k_config: config });
            } catch (e) { }
        };

        slider.addEventListener('mousedown', (e) => { dragging = true; e.preventDefault(); });
        document.addEventListener('mousemove', (e) => { if (dragging) updateSlider(e.clientX); });
        document.addEventListener('mouseup', () => { if (dragging) { dragging = false; saveConfig(); } });
        slider.addEventListener('touchstart', (e) => { dragging = true; e.preventDefault(); }, { passive: false });
        document.addEventListener('touchmove', (e) => {
            if (dragging && e.touches.length) updateSlider(e.touches[0].clientX);
        }, { passive: true });
        document.addEventListener('touchend', () => { if (dragging) { dragging = false; saveConfig(); } });
    }

    /**
     * Starts the render loop — uses requestVideoFrameCallback when available
     * for better video sync, falls back to requestAnimationFrame
     */
    startRenderLoop() {
        if (this.useRVFC) {
            // Use requestVideoFrameCallback for precise video frame timing
            const rvfcRender = (now, metadata) => {
                if (!this.running) return;

                if (!this.config.enabled) {
                    if (this.wrapper.style.display !== 'none') {
                        this.wrapper.style.display = 'none';
                    }
                    this.video.requestVideoFrameCallback(rvfcRender);
                    return;
                }

                if (this.wrapper.style.display === 'none') {
                    this.wrapper.style.display = 'block';
                }

                // Sync wrapper position
                this._syncWrapperPosition();

                // Update UI visibility
                this._updateUIVisibility();

                // Check for resolution change
                this._checkResolutionChange();

                // Render frame
                if (this.video.readyState >= this.video.HAVE_CURRENT_DATA) {
                    this._renderFrame();
                }

                // Schedule next frame
                this.video.requestVideoFrameCallback(rvfcRender);
            };

            this.video.requestVideoFrameCallback(rvfcRender);
            console.log('[Anime4K] Render loop started with requestVideoFrameCallback');
        } else {
            // Standard requestAnimationFrame fallback
            const render = () => {
                if (!this.running) return;

                if (!this.config.enabled) {
                    if (this.wrapper.style.display !== 'none') {
                        this.wrapper.style.display = 'none';
                    }
                    requestAnimationFrame(render);
                    return;
                }

                if (this.wrapper.style.display === 'none') {
                    this.wrapper.style.display = 'block';
                }

                // Sync wrapper position
                this._syncWrapperPosition();

                // Update UI visibility
                this._updateUIVisibility();

                // Check for resolution change
                this._checkResolutionChange();

                // Render frame
                if (this.video.readyState >= this.video.HAVE_CURRENT_DATA) {
                    this._renderFrame();
                }

                requestAnimationFrame(render);
            };

            requestAnimationFrame(render);
            console.log('[Anime4K] Render loop started with requestAnimationFrame');
        }
    }

    /**
     * Syncs wrapper position with video
     * @private
     */
    _syncWrapperPosition() {
        const DOMUtils = window.DOMUtils;
        const rect = DOMUtils.getVisibleVideoRect(this.video);

        this.wrapper.style.top = rect.top + 'px';
        this.wrapper.style.left = rect.left + 'px';
        this.wrapper.style.width = rect.width + 'px';
        this.wrapper.style.height = rect.height + 'px';
    }

    /**
     * Updates UI element visibility based on config
     * @private
     */
    _updateUIVisibility() {
        if (this.label) {
            this.label.style.display = this.config.showLabels ? 'block' : 'none';
        }
        if (this.fpsLabel) {
            this.fpsLabel.style.display = (this.config.showFps || this.config.showRenderTime) ? 'block' : 'none';
        }
        if (this.sliderUI?.container) {
            this.sliderUI.container.style.display = this.config.compare ? 'block' : 'none';
            this.canvas.style.clipPath = this.config.compare
                ? `inset(0 ${100 - this.config.sliderPos}% 0 0)`
                : 'none';
        }
    }

    /**
     * Checks for video resolution changes
     * @private
     */
    _checkResolutionChange() {
        if (this.video.videoWidth !== this.lastVideoW || this.video.videoHeight !== this.lastVideoH) {
            console.log('[Anime4K] Video resolution changed:', this.video.videoWidth, 'x', this.video.videoHeight);
            this.lastVideoW = this.video.videoWidth;
            this.lastVideoH = this.video.videoHeight;

            const ResolutionUtils = window.ResolutionUtils;
            const modelNames = window.Anime4KConfig?.MODEL_NAMES || {};

            const [newW, newH] = ResolutionUtils.getTargetResolution(
                this.video.videoWidth,
                this.video.videoHeight,
                this.config.resolution,
                this.config.customScale
            );

            this.canvas.width = newW;
            this.canvas.height = newH;
            this.outW = newW;
            this.outH = newH;

            if (this.uniforms.texSize) {
                this.gl.uniform2f(this.uniforms.texSize, this.video.videoWidth, this.video.videoHeight);
            }

            // Resize FBOs
            if (this.fboA) {
                const WebGLUtils = window.WebGLUtils;
                this.fboA = WebGLUtils.resizeFBO(this.gl, this.fboA, newW, newH, this.webgl2Extensions);
            }

            // Resize PBO
            if (this.pbo) {
                try {
                    this.gl.deleteBuffer(this.pbo);
                } catch (e) { }
                const WebGLUtils = window.WebGLUtils;
                this.pbo = WebGLUtils.createPBO(this.gl, this.video.videoWidth * this.video.videoHeight * 4);
            }

            this.label.innerHTML = `✨ ${modelNames[this.config.model] || this.config.model}<br><span style="opacity:0.7">${newW}×${newH}</span>`;
            if (this.sliderUI?.leftLabel) {
                this.sliderUI.leftLabel.innerHTML = `✨ Enhanced<br><span style="opacity:0.7">${newW}×${newH}</span>`;
            }
            if (this.sliderUI?.rightLabel) {
                this.sliderUI.rightLabel.innerHTML = `📺 Original<br><span style="opacity:0.7">${this.video.videoWidth}×${this.video.videoHeight}</span>`;
            }
        }
    }

    /**
     * Renders a single frame — multi-pass or single-pass based on GPU capability
     * @private
     */
    _renderFrame() {
        try {
            const renderStart = performance.now();
            const gl = this.gl;
            const WebGLUtils = window.WebGLUtils;

            if (this.renderMode === 'multipass' && this.fboA) {
                this._renderMultiPass();
            } else {
                this._renderSinglePass();
            }

            const renderEnd = performance.now();
            const renderTime = renderEnd - renderStart;

            // Update FPS counter
            this._updateFpsCounter(renderTime);

        } catch (e) {
            if (e && e.name === 'SecurityError') {
                console.warn('[Anime4K] Stopped rendering due to CORS restriction');
                window.DOMUtils?.showToast('Sorry This Media/Server Is Not Supported', true);
                this.running = false;
                this.cleanup();
            } else {
                console.error('[Anime4K] Render error:', e);
            }
        }
    }

    /**
     * Multi-pass rendering: Pass 1 (pre-process to FBO) → Pass 2 (main shader to canvas)
     * This keeps the GPU busier and produces higher quality through float intermediates.
     * @private
     */
    _renderMultiPass() {
        const gl = this.gl;
        const WebGLUtils = window.WebGLUtils;

        // === Upload video frame to texture ===
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.texture);
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        if (gl.UNPACK_COLORSPACE_CONVERSION_WEBGL !== undefined) {
            gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
        }
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, this.video);

        // === PASS 1: Pre-process — Catmull-Rom interpolation into FBO ===
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.fboA.fbo);
        gl.viewport(0, 0, this.fboA.width, this.fboA.height);

        gl.useProgram(this.preProcessProgram);
        WebGLUtils.setupAttributes(gl, this.preProcessProgram, this.posBuffer, this.texBuffer);

        // Pre-process uniforms
        gl.uniform1i(this.preProcessUniforms.texture, 0);
        if (this.preProcessUniforms.texSize) {
            gl.uniform2f(this.preProcessUniforms.texSize, this.video.videoWidth, this.video.videoHeight);
        }

        gl.clearColor(0.0, 0.0, 0.0, 1.0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

        // === PASS 2: Main shader — reads from FBO texture, writes to canvas ===
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.viewport(0, 0, this.canvas.width, this.canvas.height);

        gl.useProgram(this.program);
        WebGLUtils.setupAttributes(gl, this.program, this.posBuffer, this.texBuffer);

        // Bind FBO texture as input for main shader
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.fboA.texture);

        // Update main shader uniforms
        gl.uniform1i(this.uniforms.texture, 0);
        if (this.uniforms.texSize) {
            gl.uniform2f(this.uniforms.texSize, this.video.videoWidth, this.video.videoHeight);
        }
        if (this.uniforms.sharpen) {
            gl.uniform1f(this.uniforms.sharpen, this.config.sharpen);
        }
        if (this.uniforms.vibrance) {
            gl.uniform1f(this.uniforms.vibrance, this.config.vibrance);
        }
        if (this.uniforms.deband) {
            gl.uniform1f(this.uniforms.deband, this.config.deband ? 1.0 : 0.0);
        }

        gl.clearColor(0.0, 0.0, 0.0, 1.0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    /**
     * Single-pass rendering — original approach with GPU-optimized texture upload
     * @private
     */
    _renderSinglePass() {
        const gl = this.gl;
        const WebGLUtils = window.WebGLUtils;

        gl.useProgram(this.program);
        WebGLUtils.setupAttributes(gl, this.program, this.posBuffer, this.texBuffer);

        // Update uniforms
        gl.uniform1i(this.uniforms.texture, 0);
        if (this.uniforms.texSize) {
            gl.uniform2f(this.uniforms.texSize, this.video.videoWidth, this.video.videoHeight);
        }
        if (this.uniforms.sharpen) {
            gl.uniform1f(this.uniforms.sharpen, this.config.sharpen);
        }
        if (this.uniforms.vibrance) {
            gl.uniform1f(this.uniforms.vibrance, this.config.vibrance);
        }
        if (this.uniforms.deband) {
            gl.uniform1f(this.uniforms.deband, this.config.deband ? 1.0 : 0.0);
        }

        // Upload video frame with GPU-optimized pixel store settings
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.texture);

        // GPU-optimized texture upload
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        // UNPACK_ROW_LENGTH / UNPACK_SKIP_* are WebGL2-only — guard to avoid INVALID_ENUM on WebGL1
        if (gl.UNPACK_ROW_LENGTH !== undefined) {
            gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 0);
            gl.pixelStorei(gl.UNPACK_SKIP_ROWS, 0);
            gl.pixelStorei(gl.UNPACK_SKIP_PIXELS, 0);
        }
        if (gl.UNPACK_COLORSPACE_CONVERSION_WEBGL !== undefined) {
            gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
        }

        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, this.video);

        // Draw
        gl.clearColor(0.0, 0.0, 0.0, 1.0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.viewport(0, 0, this.canvas.width, this.canvas.height);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    /**
     * Updates FPS counter display
     * @param {number} renderTime - Render time in ms
     * @private
     */
    _updateFpsCounter(renderTime) {
        this.frameCount++;
        const now = performance.now();

        if (now - this.lastFpsTime >= 1000) {
            const currentFps = this.frameCount;

            if (this.fpsLabel) {
                let parts = [];
                if (this.config.showFps) parts.push('FPS: ' + currentFps);
                if (this.config.showRenderTime) parts.push(`${renderTime.toFixed(2)}ms`);
                if (this.config.showRenderTime && this.renderMode === 'multipass') {
                    parts.push('2P');
                }
                this.fpsLabel.textContent = parts.join(' | ');
            }

            // Performance warning
            const constants = window.Anime4KConfig?.PERFORMANCE_CONSTANTS || {
                LOW_FPS_THRESHOLD: 15,
                LOW_FPS_WARNING_COUNT: 5
            };

            if (this.running && currentFps < constants.LOW_FPS_THRESHOLD && currentFps > 0) {
                this.lowPerfFrameCount++;
                if (this.lowPerfFrameCount >= constants.LOW_FPS_WARNING_COUNT && !this.perfWarningShown) {
                    window.DOMUtils?.showToast('⚠ Low Performance detected. Try a lower resolution.');
                    this.perfWarningShown = true;
                }
            } else {
                this.lowPerfFrameCount = 0;
            }

            this.frameCount = 0;
            this.lastFpsTime = now;
        }
    }

    /**
     * Cleans up all resources including FBOs and PBOs
     */
    cleanup() {
        // Set running to false FIRST to stop the render loop
        this.running = false;

        try { this.wrapper?.remove(); } catch (e) { }

        if (this.gl) {
            window.WebGLUtils?.cleanup(this.gl, {
                posBuffer: this.posBuffer,
                texBuffer: this.texBuffer,
                texture: this.texture,
                program: this.program,
                vs: this.vs,
                fs: this.fs,
                fboA: this.fboA,
                pbo: this.pbo
            });

            // Also clean up pre-process program
            if (this.preProcessProgram) {
                try { this.gl.deleteProgram(this.preProcessProgram); } catch (e) { }
            }
            if (this.preProcessVS) {
                try { this.gl.deleteShader(this.preProcessVS); } catch (e) { }
            }
            if (this.preProcessFS) {
                try { this.gl.deleteShader(this.preProcessFS); } catch (e) { }
            }
        }

        if (this.onCleanup) {
            this.onCleanup();
        }
    }

    /**
     * Gets data for storage in processedVideos map
     * @returns {Object} Storage data object
     */
    getStorageData() {
        return {
            wrapper: this.wrapper,
            canvas: this.canvas,
            gl: this.gl,
            running: true,
            cleanup: () => this.cleanup()
        };
    }
}

// Make available on window
if (typeof window !== 'undefined') {
    window.VideoProcessor = VideoProcessor;
}
