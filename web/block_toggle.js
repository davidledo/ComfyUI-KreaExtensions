import { app } from "../../scripts/app.js";

const NUM_BLOCKS = 28;
const ROW_H = 22;
const HEADER_H = 26;
const MARGIN = 10;

function parseDisabled(value) {
    const set = new Set();
    for (const part of String(value || "").split(",")) {
        const t = part.trim();
        if (t === "") continue;
        const n = parseInt(t, 10);
        if (!Number.isNaN(n)) set.add(n);
    }
    return set;
}

function serializeDisabled(set) {
    return [...set].sort((a, b) => a - b).join(",");
}

function editorAlpha() {
    return app.canvas?.editor_alpha ?? 1;
}

function drawRowBg(ctx, x, y, w, h) {
    ctx.save();
    ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR;
    ctx.fillStyle = LiteGraph.WIDGET_BGCOLOR;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, [h * 0.5]);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
}

// Adapted from drawTogglePart in rgthree-comfy (https://github.com/rgthree/rgthree-comfy),
// MIT, Copyright (c) 2023 Regis Gaughan, III (rgthree).
function drawToggle(ctx, posX, posY, height, on) {
    ctx.save();
    const toggleRadius = height * 0.36;
    const toggleBgWidth = height * 1.5;
    ctx.beginPath();
    ctx.roundRect(posX + 4, posY + 4, toggleBgWidth - 8, height - 8, [height * 0.5]);
    ctx.globalAlpha = editorAlpha() * 0.25;
    ctx.fillStyle = "rgba(255,255,255,0.45)";
    ctx.fill();
    ctx.globalAlpha = editorAlpha();
    ctx.fillStyle = on ? "#89B" : "#888";
    const toggleX = on ? posX + height : posX + height * 0.5;
    ctx.beginPath();
    ctx.arc(toggleX, posY + height * 0.5, toggleRadius, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
    return toggleBgWidth;
}

function drawButton(ctx, x, y, w, h, label) {
    ctx.save();
    ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR;
    ctx.fillStyle = LiteGraph.WIDGET_BGCOLOR;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, [4]);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR;
    ctx.font = "11px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(label, x + w / 2, y + h / 2);
    ctx.restore();
}

app.registerExtension({
    name: "KreaExtensions.BlockToggle",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "Krea2BlockToggle") return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
            const node = this;
            node.serialize_widgets = true;

            const strWidget = node.widgets?.find((w) => w.name === "disabled_blocks");
            if (strWidget) {
                strWidget.draw = function () {};
                strWidget.computeSize = function () { return [0, -4]; };
                node._kreaStr = strWidget;
            }

            const getDisabled = () => parseDisabled(node._kreaStr?.value);
            const setDisabled = (set) => {
                if (node._kreaStr) node._kreaStr.value = serializeDisabled(set);
                node.setDirtyCanvas(true, true);
            };

            const header = {
                type: "custom",
                name: "krea_header",
                options: { serialize: false },
                _btns: [],
                computeSize(width) { return [width, HEADER_H]; },
                draw(ctx, n, width, posY) {
                    const gap = 6;
                    const w = (width - MARGIN * 2 - gap * 2) / 3;
                    const y = posY + 2;
                    const h = HEADER_H - 4;
                    this._btns = [
                        { x: MARGIN, w, fn: () => setDisabled(new Set()) },
                        { x: MARGIN + (w + gap), w, fn: () => setDisabled(new Set([...Array(NUM_BLOCKS).keys()])) },
                        {
                            x: MARGIN + (w + gap) * 2, w, fn: () => {
                                const s = getDisabled();
                                const out = new Set();
                                for (let i = 0; i < NUM_BLOCKS; i++) if (!s.has(i)) out.add(i);
                                setDisabled(out);
                            },
                        },
                    ];
                    drawButton(ctx, this._btns[0].x, y, w, h, "All On");
                    drawButton(ctx, this._btns[1].x, y, w, h, "All Off");
                    drawButton(ctx, this._btns[2].x, y, w, h, "Invert");
                },
                mouse(event, pos) {
                    if (event.type !== "pointerdown") return false;
                    for (const b of this._btns) {
                        if (pos[0] >= b.x && pos[0] <= b.x + b.w) {
                            b.fn();
                            return true;
                        }
                    }
                    return false;
                },
            };
            node.addCustomWidget(header);

            for (let i = 0; i < NUM_BLOCKS; i++) {
                const rowWidget = {
                    type: "custom",
                    name: `krea_block_${i}`,
                    options: { serialize: false },
                    block: i,
                    computeSize(width) { return [width, ROW_H]; },
                    draw(ctx, n, width, posY, height) {
                        const on = !getDisabled().has(this.block);
                        drawRowBg(ctx, MARGIN, posY, width - MARGIN * 2, height);
                        const toggleW = drawToggle(ctx, MARGIN, posY, height, on);
                        if (!on) ctx.globalAlpha = editorAlpha() * 0.5;
                        ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR;
                        ctx.font = "12px sans-serif";
                        ctx.textAlign = "left";
                        ctx.textBaseline = "middle";
                        ctx.fillText(`Block ${String(this.block).padStart(2, "0")}`, MARGIN + toggleW + 6, posY + height / 2);
                        ctx.textAlign = "right";
                        ctx.fillStyle = on ? "#9c9" : "#c88";
                        ctx.fillText(on ? "on" : "off", width - MARGIN - 8, posY + height / 2);
                        ctx.globalAlpha = editorAlpha();
                    },
                    mouse(event) {
                        if (event.type !== "pointerdown") return false;
                        const set = getDisabled();
                        set.has(this.block) ? set.delete(this.block) : set.add(this.block);
                        setDisabled(set);
                        return true;
                    },
                };
                node.addCustomWidget(rowWidget);
            }

            node.size[0] = Math.max(node.size[0], 220);
            node.size[1] = Math.max(node.size[1], node.computeSize()[1]);
            node.setDirtyCanvas(true, true);
            return r;
        };
    },
});
