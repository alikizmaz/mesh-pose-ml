/**
 * MeshPose ML — Web UI application logic.
 */

document.addEventListener('DOMContentLoaded', () => {
    const canvas = document.getElementById('canvas');
    const viewer = new MeshViewer(canvas);

    // Elements
    const fileInput = document.getElementById('file-input');
    const browseLink = document.getElementById('browse-link');
    const uploadZone = document.getElementById('upload-zone');
    const modelInfo = document.getElementById('model-info');
    const promptInput = document.getElementById('prompt-input');
    const poseBtn = document.getElementById('pose-btn');
    const exportBtn = document.getElementById('export-btn');
    const repairBtn = document.getElementById('repair-btn');
    const loadingOverlay = document.getElementById('loading-overlay');
    const loadingText = document.getElementById('loading-text');

    const deformMethod = document.getElementById('deform-method');
    const dqsFactor = document.getElementById('dqs-factor');
    const dqsFactorVal = document.getElementById('dqs-factor-val');
    const correctiveIter = document.getElementById('corrective-iter');
    const correctiveIterVal = document.getElementById('corrective-iter-val');

    // Range input labels
    dqsFactor.addEventListener('input', () => dqsFactorVal.textContent = dqsFactor.value);
    correctiveIter.addEventListener('input', () => correctiveIterVal.textContent = correctiveIter.value);

    // File upload
    browseLink.addEventListener('click', (e) => { e.preventDefault(); fileInput.click(); });
    uploadZone.addEventListener('click', () => fileInput.click());

    uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadZone.classList.add('dragover');
    });
    uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('dragover'));
    uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadZone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) uploadFile(e.dataTransfer.files[0]);
    });

    fileInput.addEventListener('change', () => {
        if (fileInput.files.length > 0) uploadFile(fileInput.files[0]);
    });

    async function uploadFile(file) {
        showLoading('Parsing model...');
        const form = new FormData();
        form.append('file', file);

        try {
            const resp = await fetch('/api/upload', { method: 'POST', body: form });
            const data = await resp.json();
            if (!resp.ok) throw new Error(data.error);

            viewer.loadMesh(data);

            // Update UI
            document.getElementById('model-name').textContent = data.name || file.name;
            document.getElementById('model-verts').textContent = data.vertices.length.toLocaleString();
            document.getElementById('model-bones').textContent = data.bones.length;
            modelInfo.classList.remove('hidden');

            updateWeightUI(data.weight_diagnostics);
            poseBtn.disabled = false;
            exportBtn.disabled = false;
        } catch (err) {
            alert('Error: ' + err.message);
        } finally {
            hideLoading();
        }
    }

    function updateWeightUI(diag) {
        const statusEl = document.getElementById('weight-status');
        const detailsEl = document.getElementById('weight-details');
        const issuesEl = document.getElementById('weight-issues');

        statusEl.classList.remove('hidden', 'healthy', 'warning', 'error');
        detailsEl.classList.remove('hidden');

        if (diag.healthy) {
            statusEl.textContent = 'Healthy';
            statusEl.classList.add('healthy');
            issuesEl.classList.add('hidden');
            repairBtn.classList.add('hidden');
        } else {
            statusEl.textContent = diag.issues.length + ' issue(s)';
            statusEl.classList.add(diag.unweighted_count > 0 ? 'error' : 'warning');
            issuesEl.innerHTML = '<ul>' + diag.issues.map(i => `<li>${i}</li>`).join('') + '</ul>';
            issuesEl.classList.remove('hidden');
            repairBtn.classList.remove('hidden');
        }

        document.getElementById('w-unnorm').textContent = diag.unnormalized_count;
        document.getElementById('w-unweighted').textContent = diag.unweighted_count;
        document.getElementById('w-hardedge').textContent = diag.hard_edge_count;
        document.getElementById('w-gradient').textContent = diag.max_weight_gradient;
        document.getElementById('w-avginf').textContent = diag.avg_influences;
    }

    // Repair weights
    repairBtn.addEventListener('click', async () => {
        showLoading('Repairing weights...');
        try {
            const resp = await fetch('/api/weights/repair', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({}),
            });
            const data = await resp.json();
            if (!resp.ok) throw new Error(data.error);
            updateWeightUI(data.after);
        } catch (err) {
            alert('Error: ' + err.message);
        } finally {
            hideLoading();
        }
    });

    // Generate pose
    poseBtn.addEventListener('click', generatePose);
    promptInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); generatePose(); }
    });

    async function generatePose() {
        const prompt = promptInput.value.trim();
        if (!prompt) return;

        showLoading('Generating pose...');
        try {
            const resp = await fetch('/api/pose', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    prompt,
                    method: deformMethod.value,
                    dqs_factor: parseFloat(dqsFactor.value),
                    corrective_iterations: parseInt(correctiveIter.value),
                }),
            });
            const data = await resp.json();
            if (!resp.ok) throw new Error(data.error);

            viewer.updateVertices(data.vertices);
            if (data.bone_transforms) {
                viewer.updateBoneTransforms(data.bone_transforms);
            }
        } catch (err) {
            alert('Error: ' + err.message);
        } finally {
            hideLoading();
        }
    }

    // Export
    exportBtn.addEventListener('click', async () => {
        const format = document.getElementById('export-format').value;
        showLoading('Exporting...');
        try {
            const resp = await fetch('/api/export', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    format,
                    vertices: viewer.currentVertices,
                }),
            });
            if (!resp.ok) {
                const data = await resp.json();
                throw new Error(data.error);
            }

            const blob = await resp.blob();
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `posed_model.${format}`;
            a.click();
            URL.revokeObjectURL(url);
        } catch (err) {
            alert('Error: ' + err.message);
        } finally {
            hideLoading();
        }
    });

    // Viewport controls
    document.getElementById('toggle-wireframe').addEventListener('click', function() {
        viewer.showWireframe = !viewer.showWireframe;
        if (viewer.currentWireframe) viewer.currentWireframe.visible = viewer.showWireframe;
        this.classList.toggle('active');
    });

    document.getElementById('toggle-skeleton').addEventListener('click', function() {
        viewer.showSkeleton = !viewer.showSkeleton;
        viewer.skeletonGroup.visible = viewer.showSkeleton;
        this.classList.toggle('active');
    });

    document.getElementById('toggle-weights').addEventListener('click', function() {
        const enabled = !this.classList.contains('active');
        viewer.toggleWeightVis(enabled);
        this.classList.toggle('active');
    });

    document.getElementById('reset-camera').addEventListener('click', () => viewer.resetCamera());

    // Loading helpers
    function showLoading(text) {
        loadingText.textContent = text;
        loadingOverlay.classList.remove('hidden');
    }
    function hideLoading() {
        loadingOverlay.classList.add('hidden');
    }
});
