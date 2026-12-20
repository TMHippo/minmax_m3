import { mkdir, cp } from "node:fs/promises";
import { rmSync } from "node:fs";
import { pathToFileURL } from "node:url";
import path from "node:path";

const repo = path.resolve(new URL(".", import.meta.url).pathname, "..");
const work = path.join(repo, ".upload-test-tmp");
process.on("exit", () => {
    try { rmSync(work, { recursive: true, force: true }); } catch {}
});

class Widget {
    constructor(name, value, opts = {}) {
        this.name = name;
        this.value = value;
        this.options = { values: [], ...opts };
        this.serialize = opts.serialize !== false;
        this.type = opts.type || null;
        this.callback = opts.callback || null;
    }
}

class FakeNode {
    constructor(nodeData) {
        this.type = nodeData.name;
        this.widgets = [];
        this.properties = {};
        this.setDirtyCanvas = () => {};
        for (const [name, def] of Object.entries(nodeData.input.required)) {
            const values = Array.isArray(def[0]) ? def[0] : null;
            this.widgets.push(new Widget(name, values ? values[0] : (def[1] && def[1].default), values ? { values } : {}));
        }
        for (const [name, def] of Object.entries(nodeData.input.optional || {})) {
            const values = Array.isArray(def[0]) ? def[0] : null;
            this.widgets.push(new Widget(name, values ? values[0] : (def[1] && def[1].default), values ? { values } : {}));
        }
    }

    widget(name) {
        const found = this.widgets.find(w => w.name === name);
        if (!found) throw new Error(`Missing widget ${name}`);
        return found;
    }

    addWidget(type, name, value, callback, opts = {}) {
        const control = new Widget(name, value, { ...opts, type, callback });
        this.widgets.push(control);
        return control;
    }
}

const schema = name => ({
    name,
    input: {
        required: {
            reference_image: [["Choose character and scene image", "ref.png"]],
            reference_video: [["Choose dance video", "clip.mp4"]],
            outfit_image: [["Choose outfit image", "outfit.png"]],
            character_image: [["Keep original", "char.png"]],
            background_image: [["Keep original", "bg.png"]],
            outfit_images: ["STRING", { default: "[]", multiline: true }],
            prompt: ["STRING", { default: "dance" }],
            seed: ["INT", { default: 1 }],
            megapixels: ["FLOAT", { default: 0.98 }],
            max_section_seconds: ["FLOAT", { default: 5 }],
            audio_mode: [["source", "generated"]],
            profile: [["int8-encoder", "primary"]],
            steps: ["INT", { default: 25 }],
            turbo: ["BOOLEAN", { default: false }],
        },
        optional: {
            transition_seconds: ["FLOAT", { default: 1.0 }],
            anchor_mode: [["auto", "supplied", "off"]],
            anchor_manifest: ["STRING", { default: "[]" }],
            quality_mode: [["pose_warn", "preview", "pose_strict"]],
            pose_model: ["STRING", { default: "" }],
        },
    },
});

const uploads = [];
let uploadedFiles = [];

async function fakeFetchApi(route, init) {
    if (route === "/upload/image") {
        const name = `dance-assets/uploaded-${uploads.length + 1}.png`;
        uploads.push(name);
        return { ok: true, status: 200, json: async () => ({ subfolder: "dance-assets", name: `uploaded-${uploads.length}.png` }) };
    }
    if (route.startsWith("/object_info/")) {
        const nodeName = route.split("/")[2];
        const extra = uploadedFiles.map((f, i) => `file-${i}.png`);
        const data = schema(nodeName);
        data.input.required.character_image[0] = ["Keep original", ...extra];
        data.input.required.background_image[0] = ["Keep original", ...extra];
        data.input.required.reference_image[0] = ["Choose character and scene image", ...extra];
        data.input.required.outfit_image[0] = ["Choose outfit image", ...extra];
        return { ok: true, status: 200, json: async () => ({ [nodeName]: data }) };
    }
    return { ok: false, status: 404, json: async () => ({}) };
}

// Browser stubs before importing the extension modules.
const extensions = [];
globalThis.window = globalThis;
globalThis.alert = message => { throw new Error(`alert: ${message}`); };
globalThis.document = {
    createElement(tag) {
        if (tag !== "input") throw new Error(`Unexpected element ${tag}`);
        const picker = {
            type: "", accept: "", multiple: false, onchange: null,
            files: [],
            click() { if (this.onchange) this.onchange(); },
        };
        return picker;
    },
};
const appModule = `export const app = { registerExtension: ext => globalThis.__extensions.push(ext) };\n`;
const apiModule = `export const api = { fetchApi: (route, init) => globalThis.__fetchApi(route, init) };\n`;
globalThis.__fetchApi = fakeFetchApi;
globalThis.__extensions = [];

rmSync(work, { recursive: true, force: true });
await mkdir(path.join(work, "scripts"), { recursive: true });
await writeFile(path.join(work, "scripts", "app.js"), appModule);
await writeFile(path.join(work, "scripts", "api.js"), apiModule);

async function writeFile(target, content) {
    const { writeFileSync } = await import("node:fs");
    const { mkdirSync } = await import("node:fs");
    mkdirSync(path.dirname(target), { recursive: true });
    writeFileSync(target, content);
}

async function loadExtension(sourceRel, targetRel) {
    const source = path.join(repo, sourceRel);
    const target = path.join(work, targetRel);
    await mkdir(path.dirname(target), { recursive: true });
    await cp(source, target);
    return import(pathToFileURL(target).href);
}

function pickFiles(picker, names) {
    picker.files = names.map(name => ({ name }));
}

async function settle(rounds = 12) {
    for (let i = 0; i < rounds; i++) await new Promise(resolve => setImmediate(resolve));
}

const assert = (condition, message) => { if (!condition) throw new Error(message); };

async function exercise(jsRel, tempRel, names, scene, single, photo) {
    await loadExtension(jsRel, tempRel);
    const extension = globalThis.__extensions[globalThis.__extensions.length - 1];
    const nodeData = schema(names[0]);
    const nodeType = { prototype: { onNodeCreated: function () {} } };
    extension.beforeRegisterNodeDef(nodeType, nodeData);
    assert(nodeType.prototype.onNodeCreated !== undefined, "extension did not hook onNodeCreated");
    const node = new FakeNode(nodeData);
    nodeType.prototype.onNodeCreated.call(node);
    const buttons = node.widgets.filter(w => w.type === "button");
    assert(buttons.length >= 3, `expected upload buttons on ${names[0]}, got ${buttons.length}`);
    const realCreate = globalThis.document.createElement;

    if (!photo) {
        const addOutfits = node.widgets.find(w => w.name === (single ? "3. Upload outfit image" : (scene ? "3. Add outfit images (multiple)" : "Add outfit images (multiple)")));
        assert(addOutfits, `missing outfit button on ${names[0]}`);
        const picker = globalThis.document.createElement("input");
        const realCreate = globalThis.document.createElement;
        globalThis.document.createElement = tag => picker;
        try {
            pickFiles(picker, ["outfit.png"]);
            await addOutfits.callback();
            await settle();
        } finally {
            globalThis.document.createElement = realCreate;
        }
        const outfitValue = node.widget(single ? "outfit_image" : "outfit_images").value;
        assert(String(outfitValue).includes("uploaded-"), `outfit upload did not land in widget: ${outfitValue}`);

        if (!single && !photo) {
            const clear = node.widgets.find(w => w.name === "Clear outfit list");
            assert(clear, "missing clear button");
            await clear.callback();
            assert(node.widget("outfit_images").value === "[]", "clear did not reset outfit list");
        }
    }

    const anchorButton = node.widgets.find(w => w.name === "Add edited pose/outfit anchor");
    assert(anchorButton, "missing anchor button");
    node.widget("Edited anchor time (seconds)").value = 2.5;
    node.widget("Edited anchor outfit number").value = 2;
    const anchorPicker = globalThis.document.createElement("input");
    globalThis.document.createElement = tag => anchorPicker;
    try {
        pickFiles(anchorPicker, ["anchor.png"]);
        await anchorButton.callback();
        await settle();
    } finally {
        globalThis.document.createElement = realCreate;
    }
    const manifest = JSON.parse(node.widget("anchor_manifest").value);
    assert(manifest.length === 1 && manifest[0].frame === 60 && manifest[0].outfit_index === 2,
        `anchor manifest wrong: ${JSON.stringify(manifest)}`);

    const refresh = node.widgets.find(w => w.name === "Refresh uploaded files");
    assert(refresh, "missing refresh button");
    uploadedFiles = ["fresh.png"];
    await refresh.callback();
    const comboField = scene ? "reference_image" : "character_image";
    assert(node.widget(comboField).options.values.includes("file-0.png"),
        "refresh did not update combo values");
}

await exercise("custom_nodes/m3_lowvram/web/dance_workflow.js", "custom_nodes/m3_lowvram/web/dance_workflow.js",
    ["H3DanceWorkflow"], false, false, false);
await exercise("custom_nodes/m3_lowvram/web/dance_workflow.js", "custom_nodes/m3_lowvram/web/dance_workflow_scene.js",
    ["H3SceneDanceMultipleOutfits"], true, false, false);
await exercise("custom_nodes/m3_lowvram/web/dance_workflow.js", "custom_nodes/m3_lowvram/web/dance_workflow_single.js",
    ["H3SceneDanceSingleOutfit"], true, true, false);
await exercise("custom_nodes/m3_lowvram/web/dance_workflow.js", "custom_nodes/m3_lowvram/web/dance_workflow_photo.js",
    ["H3PhotoDance"], true, true, true);
await exercise("custom_nodes/m3_dance_fast/web/dance_fast.js", "custom_nodes/m3_dance_fast/web/dance_fast.js",
    ["H3DanceWorkflowFast"], false, false, false);
await exercise("custom_nodes/m3_dance_fast/web/dance_fast.js", "custom_nodes/m3_dance_fast/web/dance_fast_photo.js",
    ["H3PhotoDanceFast"], true, true, true);

console.log(`dance_uploads.mjs: all upload widget scenarios passed (${uploads.length} uploads)`);
