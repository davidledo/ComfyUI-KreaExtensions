import { app } from "../../scripts/app.js";

const BLOCK_RE = /^block_\d+$/;

function setAll(node, value) {
    for (const w of node.widgets || []) {
        if (w.name && BLOCK_RE.test(w.name)) {
            w.value = value;
            w.callback?.(value);
        }
    }
    node.setDirtyCanvas(true, true);
}

app.registerExtension({
    name: "KreaExtensions.BlockWeights",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "Krea2BlockWeights") return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
            const node = this;

            const buttons = [
                node.addWidget("button", "All \u2192 0", null, () => setAll(node, 0.0)),
                node.addWidget("button", "All \u2192 1", null, () => setAll(node, 1.0)),
            ];
            for (const b of buttons) {
                b.options = b.options || {};
                b.options.serialize = false;
                node.widgets.splice(node.widgets.indexOf(b), 1);
            }
            node.widgets.unshift(...buttons);

            return r;
        };
    },
});
