(function armatureIIFE() {
    const container = document.querySelector("#r_armature");
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);

    const renderer = new THREE.WebGLRenderer();
    renderer.setSize(window.innerWidth, window.innerHeight);
    container.appendChild(renderer.domElement);

    const geometry = new THREE.BoxGeometry(1, 1, 1);
    const material = new THREE.MeshBasicMaterial({ color: 0x00ff00 });
    const cube = new THREE.Mesh(geometry, material);
    scene.add(cube);

    camera.position.z = 5;

    const controls = new OrbitControls( camera, renderer.domElement );
    controls.update();
    controls.enableDamping = false;
    controls.autoRotate = false;

    function animate() {
        controls.update(1/60);
        renderer.render(scene, camera);
        requestAnimationFrame(animate);
    }
    requestAnimationFrame(animate);
})();
addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
        const cont = document.querySelector("#r_armature");
        cont.style.display = cont.style.display === "block" ? "none" : "block";
    }
});