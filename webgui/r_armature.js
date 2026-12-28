(function armatureIIFE() {
    const container = document.querySelector("#r_armature");
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);

    const renderer = new THREE.WebGLRenderer({
        antialias: true,
        powerPreference: "low-power"
    });
    renderer.setSize(window.innerWidth, window.innerHeight);
    container.appendChild(renderer.domElement);

    const geometry = new THREE.BoxGeometry(1, 1, 1);
    const material = new THREE.MeshPhongMaterial({ color: 0xffffff });
    const cube = new THREE.Mesh(geometry, material);
    scene.add(cube);

    const gridHelper = new THREE.GridHelper(10, 100, 0x444444, 0x222222);
    scene.add(gridHelper);

    const axisHelper = new THREE.AxisHelper(10);
    axisHelper.position.y = 1e-3
    scene.add(axisHelper);

    const directionalLight = new THREE.DirectionalLight(0xffffff, 0.75);
    directionalLight.position.set(4, 5, 6);
    directionalLight.target.position.set(0, 0, 0);
    scene.add(directionalLight);

    const directionalLight2 = new THREE.DirectionalLight(0xffffff, 0.2);
    directionalLight2.position.set(-4, -5, -6);
    directionalLight2.target.position.set(0, 0, 0);
    scene.add(directionalLight2);

    const light = new THREE.AmbientLight( 0x303030 );
    scene.add( light );

    camera.position.z = 5;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.update();
    controls.enableDamping = true;
    controls.enablePan = false;
    controls.dampingFactor = 0.17;
    this.zoomSpeed = 10.0;
    controls.autoRotate = false;
    controls.mouseButtons = { LEFT: THREE.MOUSE.MIDDLE, MIDDLE: THREE.MOUSE.LEFT, RIGHT: THREE.MOUSE.LEFT };

    function animate() {
        controls.update(1 / 60);
        renderer.render(scene, camera);
        requestAnimationFrame(animate);
    }
    requestAnimationFrame(animate);
    addEventListener("resize", () => {
        renderer.setSize(window.innerWidth, window.innerHeight);
        camera.aspect = window.innerWidth / window.innerHeight;
    });
})();
addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
        const cont = document.querySelector("#r_armature");
        cont.style.display = cont.style.display === "block" ? "none" : "block";
    }
});