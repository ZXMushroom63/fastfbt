function download(filename, text) {
    var element = document.createElement('a');
    element.setAttribute('href', 'data:text/plain;charset=utf-8,' + encodeURIComponent(text));
    element.setAttribute('download', filename);
    element.click();
}
function evaluateWeightedArray(arr) {
    let sum = 0;
    let deno = 0;
    arr.forEach(v => {
        sum += v.x;
        deno += v.w;
    });
    return sum / deno; //return NaN if deno is 0
}
let trainingBegan = false;
let trainingKeypoints = 0;
const skeletonTraining = structuredClone(SKELETON133.bones).map(bone => Object.assign(bone, { length_data: [] }));
const TOTAL_TRAINING_POINTS = 650;
const cyrb53 = function (str, seed = 0) {
    let h1 = 0xdeadbeef ^ seed, h2 = 0x41c6ce57 ^ seed;
    for (let i = 0, ch; i < str.length; i++) {
        ch = str.charCodeAt(i);
        h1 = Math.imul(h1 ^ ch, 2654435761);
        h2 = Math.imul(h2 ^ ch, 1597334677);
    }
    h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507);
    h1 ^= Math.imul(h2 ^ (h2 >>> 13), 3266489909);
    h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507);
    h2 ^= Math.imul(h1 ^ (h1 >>> 13), 3266489909);
    return 4294967296 * (2097151 & h2) + (h1 >>> 0);
};
function hash(o) {
    return cyrb53(JSON.stringify(o));
}
(function armatureIIFE() {
    const container = document.querySelector("#r_armature");
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);
    const raycaster = new THREE.Raycaster();
    const mouse = new THREE.Vector2();

    const renderer = new THREE.WebGLRenderer({
        antialias: true,
        powerPreference: "low-power"
    });
    renderer.setSize(window.innerWidth, window.innerHeight);
    container.appendChild(renderer.domElement);
    let rect = renderer.domElement.getBoundingClientRect();

    const textOverlay = document.createElement("span");
    textOverlay.id = "armature-overlay";
    textOverlay.innerText = "Armature Remapper";
    container.appendChild(textOverlay);

    const rootMat = new THREE.MeshPhongMaterial({ color: 0xff2222, flatShading: true });
    const standardMat = new THREE.MeshPhongMaterial({ color: 0xffffff, flatShading: true });
    const selectedMat = new THREE.MeshBasicMaterial({ color: 0xdd9944, flatShading: true, wireframe: true });
    const activeMat = new THREE.MeshBasicMaterial({ color: 0x33ffff, flatShading: true, wireframe: true });
    const lineDrawMatA = new THREE.LineBasicMaterial({ color: 0xff00ff });
    const lineDrawMatB = new THREE.LineBasicMaterial({ color: 0x00ff00 });

    //const testcube = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), standardMat);
    //scene.add(testcube);

    const gridHelper = new THREE.GridHelper(10, 100, 0x444444, 0x222222);
    scene.add(gridHelper);

    const axisHelper = new THREE.AxisHelper(10);
    axisHelper.position.y = 1e-3;
    scene.add(axisHelper);

    const directionalLight = new THREE.DirectionalLight(0xffffff, 0.75);
    directionalLight.position.set(4, 5, 6);
    directionalLight.target.position.set(0, 0, 0);
    scene.add(directionalLight);

    const directionalLight2 = new THREE.DirectionalLight(0xffffff, 0.2);
    directionalLight2.position.set(-4, -5, -6);
    directionalLight2.target.position.set(0, 0, 0);
    scene.add(directionalLight2);

    const light = new THREE.AmbientLight(0x303030);
    scene.add(light);

    camera.position.x = 2;
    camera.position.z = 2;
    camera.position.y = 2;
    camera.lookAt(new THREE.Vector3(0, 0, 0));

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.update();
    controls.enableDamping = true;
    //controls.enablePan = false;
    controls.dampingFactor = 0.17;
    this.zoomSpeed = 10.0;
    controls.autoRotate = false;
    controls.mouseButtons = { LEFT: THREE.MOUSE.MIDDLE, MIDDLE: THREE.MOUSE.LEFT, RIGHT: THREE.MOUSE.RIGHT };

    function animate() {
        controls.update(1 / 60);
        renderer.render(scene, camera);
        requestAnimationFrame(animate);
    }
    requestAnimationFrame(animate);
    addEventListener("resize", () => {
        renderer.setSize(window.innerWidth, window.innerHeight);
        camera.aspect = window.innerWidth / window.innerHeight;
        rect = renderer.domElement.getBoundingClientRect();
    });

    const statesocket = new WebSocket("/statepipe0");
    let prevHash = -1;
    const armature_parts = [];
    function buildBone(bone) {
        // blender is z-up, three.js is y-up
        const t = bone.tail;
        const h = bone.head;
        const len = Math.sqrt(Math.pow(t[0] - h[0], 2) + Math.pow(t[1] - h[1], 2) + Math.pow(t[2] - h[2], 2));
        const geom = new THREE.ConeGeometry(Math.min(0.1, len / 3), len, 12);
        const obj = new THREE.Mesh(
            geom,
            (bone.name === activeObject && activeMat) ||
            (bone.selected && selectedMat) ||
            (bone.is_root && rootMat) ||
            standardMat
        );
        obj.name = bone.name;
        const head = new THREE.Vector3(-h[0], h[2], h[1]);
        const tail = new THREE.Vector3(-t[0], t[2], t[1]);
        const dir = tail.clone().sub(head).normalize();
        const localForward = new THREE.Vector3(0, 1, 0);
        obj.quaternion.setFromUnitVectors(localForward, dir);
        obj.position.copy(head.clone().add(tail.clone().sub(head).multiplyScalar(0.5)));
        obj.bone = bone;
        scene.add(obj);
        armature_parts.push(obj);
        bone.children.forEach(buildBone);
    }
    let hoveredObject = null;
    let activeObject = null;
    renderer.domElement.addEventListener("mousemove", (e) => {
        if (rect.height === 0) {
            rect = renderer.domElement.getBoundingClientRect();
        }
        mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
        mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
        raycaster.setFromCamera(mouse, camera);
        const intersects = raycaster.intersectObjects(armature_parts, false);
        if (intersects[0]) {
            hoveredObject = intersects[0].object.name;
        } else {
            hoveredObject = null;
        }
    });
    renderer.domElement.addEventListener("mouseout", (e) => {
        hoveredObject = null;
    });
    let mbDown = {};
    renderer.domElement.addEventListener("mousedown", (e) => {
        mbDown = {t:Date.now(), x: e.x, y: e.y};
    });
    renderer.domElement.addEventListener("click", (e) => {
        if (!globalThis.last_rpacket) {
            return;
        }
        if ((Date.now() - mbDown.t) > 230) {
            return;
        }
        if (Math.abs(e.x - mbDown.x)+Math.abs(e.y - mbDown.y) > 15) {
            return;
        }
        activeObject = hoveredObject;
        destroyArmature();
        Object.values(last_rpacket.roots).forEach(root => {
            buildBone(root);
        });
    });
    function destroyArmature(alternate, keepGeo) {
        (alternate || armature_parts).forEach(part => {
            if (!keepGeo) {
                part.geometry.dispose();
            }
            scene.remove(part);
        });
        (alternate || armature_parts).splice(0, (alternate || armature_parts).length);
    }
    statesocket.addEventListener("message", (msg) => {
        const packet = JSON.parse(msg.data);
        globalThis.last_rpacket = packet;

        textOverlay.innerText = "Armature Remapper\n" +
            `Selected armature: ${packet.has_armature ? packet.armature_name : "[none selected]"}\n` +
            `Root bones=[${packet.has_armature ? Object.keys(packet.roots).join(",") : "N/A"}]\n`;
        const newHash = hash(packet);
        if (packet.has_armature && newHash !== prevHash) {
            destroyArmature();
            prevHash = newHash;
            // build an armature rig ig
            Object.values(packet.roots).forEach(root => {
                buildBone(root);
            });
        } else if (!packet.has_armature) {
            //kill armature tagged objects
            prevHash = -1;
            destroyArmature();
        }
    });
    const personParts = [];
    setInterval(() => {
        destroyArmature(personParts, true);
        if (!latestPose || !latestPose.scores?.[0]) {
            return;
        }
        const k3p = latestPose.kpts_3d_raw[0];
        const k3ps = latestPose.kpts_3d_solved[0];
        const conf = latestPose.scores[0];
        SKELETON133.bones.forEach(x => {
            const minConf = Math.min(conf[x.start_idx], conf[x.end_idx]);
            if (minConf < 0.5) {
                return;
            }
            const startS = k3ps[x.start_idx];
            const endS = k3ps[x.end_idx];
            const start = k3p[x.start_idx];
            const end = k3p[x.end_idx];
            let geo = new THREE.Geometry();
            geo.vertices.push(
                ...[startS, endS].map(x => new THREE.Vector3(x[0] - 1, x[2], -x[1]))
            );
            const line = new THREE.Line(geo, lineDrawMatA);
            scene.add(line);
            personParts.push(line);
            let geo2 = new THREE.Geometry();
            geo2.vertices.push(
                ...[start, end].map(x => new THREE.Vector3(x[0] + 1, x[2], -x[1]))
            );
            const line2 = new THREE.Line(geo2, lineDrawMatB);
            scene.add(line2);
            personParts.push(line2);
        });
        if (trainingKeypoints < TOTAL_TRAINING_POINTS && trainingBegan) {
            quality = 1.0;
            trainingKeypoints++;
            const CUTOFF = 0.65;
            skeletonTraining.forEach(bb => {
                if (conf[bb.start_idx] < CUTOFF || conf[bb.end_idx] < CUTOFF) {
                    return;
                }
                const ikWeightA = Math.pow(conf[bb.start_idx], 2);
                const ikWeightB = Math.pow(conf[bb.end_idx], 2);
                const fW = Math.min(ikWeightA, ikWeightB);
                const A = k3p[bb.start_idx];
                const B = k3p[bb.end_idx];
                const L3 = Math.sqrt(
                    Math.pow(A[0] - B[0], 2) +
                    Math.pow(A[1] - B[1], 2) +
                    Math.pow(A[2] - B[2], 2)
                );
                bb.length_data.push({
                    x: L3,
                    w: fW
                });
            });
            if (trainingKeypoints === TOTAL_TRAINING_POINTS) {
                const out = skeletonTraining.map(k => Object.assign({ L3: evaluateWeightedArray(k.length_data) }, k));
                out.forEach(x => {
                    delete x.length_data;

                    // symmetrise length
                    if (x.symm) {
                        return; // already symmetrised
                    }
                    const complementName = swapLR(x.name);
                    const other = out.find(y => y.name === complementName);
                    if (!other) {
                        console.log(`Bone ${x.name} has no complement!`);
                        x.symm = false;
                        return;
                    }
                    x.symm = true;
                    other.symm = true;
                    const L3avg = (x.L3 + other.L3) / 2;
                    x.L3 = L3avg;
                    other.L3 = L3avg;
                });
                const hipShoulderUnit = out.find(x => x.name === "left_shoulder_to_left_hip").L3;
                out.forEach(x => {
                    x.L3norm = x.L3 / hipShoulderUnit; //unit that doesnt drift with scale
                });

                globalThis.SK_TRAIN_DUMP = out;
                document.querySelector("#train_btn").innerText = `Download SK (K)`;
            }
        }
    }, 1000 / 10);
})();
addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
        toggleArmatureViewer();
    }
    if (e.key === "k") {
        startSkeletonTraining();
    }
});
addEventListener("load", () => {
    document.querySelector("#armature_btn").addEventListener("click", (e) => {
        toggleArmatureViewer();
    });
    document.querySelector("#train_btn").addEventListener("click", (e) => {
        startSkeletonTraining();
    });
});

function toggleArmatureViewer() {
    const cont = document.querySelector("#r_armature");
    cont.style.display = cont.style.display === "block" ? "none" : "block";
}
function swapLR(str) {
    return str.split("left").map(r => r.split("right").join("left")).join("right");
}
let _skTrainQueued = false;
function startSkeletonTraining() {
    if (globalThis.SK_TRAIN_DUMP) {
        download("SKDUMP.json", JSON.stringify(globalThis.SK_TRAIN_DUMP, null, 4));
    }
    if (_skTrainQueued) {
        return;
    }
    _skTrainQueued = true;
    for (let i = 0; i < 50; i++) {
        setTimeout(() => {
            document.querySelector("#train_btn").innerText = `IN: ${(5 - (i / 50)).toFixed(1)}s`;
        }, i * 100);
    }
    setTimeout(() => {
        document.querySelector("#train_btn").innerText = `[!training] UP [!]`;
        trainingBegan = true;
    }, 5000);
}