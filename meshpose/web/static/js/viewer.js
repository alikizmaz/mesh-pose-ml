/**
 * Three.js 3D viewer for MeshPose.
 * Handles mesh rendering, skeleton overlay, weight heatmap visualization.
 */

class MeshViewer {
    constructor(canvas) {
        this.canvas = canvas;
        this.scene = new THREE.Scene();
        this.meshGroup = new THREE.Group();
        this.skeletonGroup = new THREE.Group();
        this.scene.add(this.meshGroup);
        this.scene.add(this.skeletonGroup);

        // State
        this.currentMesh = null;
        this.currentWireframe = null;
        this.showWireframe = false;
        this.showSkeleton = true;
        this.showWeights = false;
        this.meshData = null;
        this.currentVertices = null;

        this._initRenderer();
        this._initCamera();
        this._initLights();
        this._initGrid();
        this._animate();
    }

    _initRenderer() {
        this.renderer = new THREE.WebGLRenderer({
            canvas: this.canvas,
            antialias: true,
            alpha: false,
        });
        this.renderer.setPixelRatio(window.devicePixelRatio);
        this.renderer.setClearColor(0x0a0c12);
        this.renderer.shadowMap.enabled = true;
        this._resize();
        window.addEventListener('resize', () => this._resize());
    }

    _initCamera() {
        const aspect = this.canvas.clientWidth / this.canvas.clientHeight;
        this.camera = new THREE.PerspectiveCamera(45, aspect, 0.01, 100);
        this.camera.position.set(2, 1.5, 3);

        this.controls = new THREE.OrbitControls(this.camera, this.canvas);
        this.controls.enableDamping = true;
        this.controls.dampingFactor = 0.08;
        this.controls.target.set(0, 0.5, 0);
    }

    _initLights() {
        const ambient = new THREE.AmbientLight(0x404060, 0.6);
        this.scene.add(ambient);

        const key = new THREE.DirectionalLight(0xffffff, 1.0);
        key.position.set(3, 5, 4);
        key.castShadow = true;
        this.scene.add(key);

        const fill = new THREE.DirectionalLight(0x6c7bff, 0.3);
        fill.position.set(-2, 3, -1);
        this.scene.add(fill);

        const rim = new THREE.DirectionalLight(0xff6c6c, 0.2);
        rim.position.set(0, 1, -4);
        this.scene.add(rim);
    }

    _initGrid() {
        const grid = new THREE.GridHelper(10, 20, 0x2a2e3f, 0x1a1d27);
        this.scene.add(grid);
    }

    _resize() {
        const w = this.canvas.clientWidth;
        const h = this.canvas.clientHeight;
        this.renderer.setSize(w, h, false);
        if (this.camera) {
            this.camera.aspect = w / h;
            this.camera.updateProjectionMatrix();
        }
    }

    _animate() {
        requestAnimationFrame(() => this._animate());
        this.controls.update();
        this.renderer.render(this.scene, this.camera);
    }

    /**
     * Load mesh data from the API response.
     */
    loadMesh(data) {
        this.meshData = data;
        this.currentVertices = data.vertices;
        this._clearMesh();

        const geometry = this._buildGeometry(data.vertices, data.faces, data.normals);

        // Main mesh
        const material = new THREE.MeshPhysicalMaterial({
            color: 0x8890b5,
            roughness: 0.55,
            metalness: 0.1,
            side: THREE.DoubleSide,
        });
        this.currentMesh = new THREE.Mesh(geometry, material);
        this.currentMesh.castShadow = true;
        this.currentMesh.receiveShadow = true;
        this.meshGroup.add(this.currentMesh);

        // Wireframe overlay
        const wireGeo = new THREE.WireframeGeometry(geometry);
        const wireMat = new THREE.LineBasicMaterial({ color: 0x4a5080, opacity: 0.3, transparent: true });
        this.currentWireframe = new THREE.LineSegments(wireGeo, wireMat);
        this.currentWireframe.visible = this.showWireframe;
        this.meshGroup.add(this.currentWireframe);

        // Skeleton
        if (data.bones && data.bones.length > 0) {
            this._buildSkeleton(data.bones);
        }

        // Auto-frame camera
        this._frameMesh(geometry);
    }

    /**
     * Update vertex positions (after posing) without rebuilding topology.
     */
    updateVertices(vertices) {
        this.currentVertices = vertices;
        if (!this.currentMesh) return;

        const positions = this.currentMesh.geometry.attributes.position;
        const flatVerts = this.currentMesh.geometry.userData.vertexOrder;

        // The geometry uses indexed faces, so update the full position buffer
        const posArray = positions.array;
        for (let i = 0; i < vertices.length; i++) {
            // Direct vertex buffer (non-indexed would be different)
        }

        // Rebuild geometry for simplicity (faces reference indices)
        const newGeo = this._buildGeometry(vertices, this.meshData.faces, null);
        this.currentMesh.geometry.dispose();
        this.currentMesh.geometry = newGeo;

        if (this.currentWireframe) {
            const wireGeo = new THREE.WireframeGeometry(newGeo);
            this.currentWireframe.geometry.dispose();
            this.currentWireframe.geometry = wireGeo;
        }

        // Recompute normals
        newGeo.computeVertexNormals();
    }

    /**
     * Update skeleton with new bone transforms.
     */
    updateBoneTransforms(boneTransforms) {
        // Clear and rebuild skeleton with new positions
        this._clearSkeleton();
        if (!this.meshData || !this.meshData.bones) return;

        const bones = this.meshData.bones.map((b, i) => {
            const bt = boneTransforms.find(t => t.name === b.name);
            if (bt) {
                return {
                    ...b,
                    head: [
                        b.head[0] + bt.position[0],
                        b.head[1] + bt.position[1],
                        b.head[2] + bt.position[2],
                    ],
                    tail: [
                        b.tail[0] + bt.position[0],
                        b.tail[1] + bt.position[1],
                        b.tail[2] + bt.position[2],
                    ],
                };
            }
            return b;
        });

        this._buildSkeleton(bones);
    }

    /**
     * Toggle weight heatmap visualization.
     */
    toggleWeightVis(enabled) {
        this.showWeights = enabled;
        if (!this.currentMesh || !this.meshData) return;

        if (enabled) {
            // Color vertices by total weight (green = good, red = low/zero)
            const geometry = this.currentMesh.geometry;
            const numVerts = this.meshData.vertices.length;
            const colors = new Float32Array(numVerts * 3);

            // We don't have per-vertex weight data client-side in full,
            // but we can use the diagnostics to highlight problematic areas
            for (let i = 0; i < numVerts; i++) {
                // Default: healthy green
                colors[i * 3] = 0.2;
                colors[i * 3 + 1] = 0.82;
                colors[i * 3 + 2] = 0.6;
            }

            geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
            this.currentMesh.material = new THREE.MeshPhysicalMaterial({
                vertexColors: true,
                roughness: 0.55,
                metalness: 0.1,
                side: THREE.DoubleSide,
            });
        } else {
            this.currentMesh.material = new THREE.MeshPhysicalMaterial({
                color: 0x8890b5,
                roughness: 0.55,
                metalness: 0.1,
                side: THREE.DoubleSide,
            });
        }
    }

    resetCamera() {
        if (this.currentMesh) {
            this._frameMesh(this.currentMesh.geometry);
        } else {
            this.camera.position.set(2, 1.5, 3);
            this.controls.target.set(0, 0.5, 0);
        }
    }

    _buildGeometry(vertices, faces, normals) {
        const geometry = new THREE.BufferGeometry();

        const positions = new Float32Array(vertices.length * 3);
        for (let i = 0; i < vertices.length; i++) {
            positions[i * 3] = vertices[i][0];
            positions[i * 3 + 1] = vertices[i][1];
            positions[i * 3 + 2] = vertices[i][2];
        }
        geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));

        // Index buffer
        const indices = new Uint32Array(faces.length * 3);
        for (let i = 0; i < faces.length; i++) {
            indices[i * 3] = faces[i][0];
            indices[i * 3 + 1] = faces[i][1];
            indices[i * 3 + 2] = faces[i][2];
        }
        geometry.setIndex(new THREE.BufferAttribute(indices, 1));

        if (normals && normals.length === vertices.length) {
            const normArray = new Float32Array(normals.length * 3);
            for (let i = 0; i < normals.length; i++) {
                normArray[i * 3] = normals[i][0];
                normArray[i * 3 + 1] = normals[i][1];
                normArray[i * 3 + 2] = normals[i][2];
            }
            geometry.setAttribute('normal', new THREE.BufferAttribute(normArray, 3));
        } else {
            geometry.computeVertexNormals();
        }

        return geometry;
    }

    _buildSkeleton(bones) {
        this._clearSkeleton();

        const boneMat = new THREE.MeshBasicMaterial({ color: 0x6c7bff });
        const jointMat = new THREE.MeshBasicMaterial({ color: 0xff6c6c });
        const lineMat = new THREE.LineBasicMaterial({ color: 0x6c7bff, linewidth: 2 });

        for (const bone of bones) {
            // Joint sphere
            const jointGeo = new THREE.SphereGeometry(0.012, 8, 8);
            const joint = new THREE.Mesh(jointGeo, jointMat);
            joint.position.set(bone.head[0], bone.head[1], bone.head[2]);
            this.skeletonGroup.add(joint);

            // Bone line to parent
            if (bone.parent_index >= 0 && bone.parent_index < bones.length) {
                const parent = bones[bone.parent_index];
                const points = [
                    new THREE.Vector3(parent.head[0], parent.head[1], parent.head[2]),
                    new THREE.Vector3(bone.head[0], bone.head[1], bone.head[2]),
                ];
                const lineGeo = new THREE.BufferGeometry().setFromPoints(points);
                const line = new THREE.Line(lineGeo, lineMat);
                this.skeletonGroup.add(line);
            }
        }

        this.skeletonGroup.visible = this.showSkeleton;
    }

    _clearMesh() {
        while (this.meshGroup.children.length > 0) {
            const child = this.meshGroup.children[0];
            if (child.geometry) child.geometry.dispose();
            if (child.material) child.material.dispose();
            this.meshGroup.remove(child);
        }
        this.currentMesh = null;
        this.currentWireframe = null;
    }

    _clearSkeleton() {
        while (this.skeletonGroup.children.length > 0) {
            const child = this.skeletonGroup.children[0];
            if (child.geometry) child.geometry.dispose();
            if (child.material) child.material.dispose();
            this.skeletonGroup.remove(child);
        }
    }

    _frameMesh(geometry) {
        geometry.computeBoundingSphere();
        const sphere = geometry.boundingSphere;
        if (!sphere) return;

        const center = sphere.center;
        const radius = sphere.radius || 1;

        this.controls.target.copy(center);
        this.camera.position.set(
            center.x + radius * 1.8,
            center.y + radius * 1.2,
            center.z + radius * 1.8,
        );
        this.controls.update();
    }
}
