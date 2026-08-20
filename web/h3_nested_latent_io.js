import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";


async function uploadLatent(node, file) {
    if (!file.name.toLowerCase().endsWith(".latent")) {
        throw new Error("Only .latent files are supported.");
    }

    const body = new FormData();
    // A unique server-side name avoids ComfyUI's duplicate-name path, which
    // hashes both complete files in memory and is expensive for large latents.
    const uniqueToken = globalThis.crypto?.randomUUID?.()
        ?? `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
    const uniqueName = `${uniqueToken}-${file.name}`;
    body.append("image", file, uniqueName);
    body.append("type", "input");
    body.append("subfolder", "h3_latents");
    body.append("overwrite", "false");

    const response = await api.fetchApi("/upload/image", {
        method: "POST",
        body,
    });
    if (!response.ok) {
        throw new Error(`Upload failed (${response.status} ${response.statusText}).`);
    }

    const result = await response.json();
    const relative = result.subfolder ? `${result.subfolder}/${result.name}` : result.name;
    const value = `input::${relative}`;
    const libraryWidget = node.widgets?.find(
        (candidate) => candidate.name === "library_file",
    );
    const emptySelection = libraryWidget?.options?.values?.find(
        (candidate) => candidate.startsWith("(no .latent files found"),
    );
    if (libraryWidget && emptySelection) {
        // Ensure a later library selection is a real value change. Do not call
        // its callback here: that callback intentionally clears uploaded_file.
        libraryWidget.value = emptySelection;
    }
    const widget = node.widgets?.find((candidate) => candidate.name === "uploaded_file");
    if (!widget) {
        throw new Error("The uploaded_file widget is missing.");
    }
    widget.value = value;
    widget.callback?.(value);
    node.graph?.setDirtyCanvas(true, true);
}


app.registerExtension({
    name: "C.C.H3NestedLatentIO.Upload",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "H3LoadNestedLatent") {
            return;
        }

        const previousOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            previousOnNodeCreated?.apply(this, arguments);

            const chooseFile = () => {
                const input = document.createElement("input");
                input.type = "file";
                input.accept = ".latent";
                input.style.display = "none";
                document.body.appendChild(input);
                input.addEventListener(
                    "change",
                    async () => {
                        try {
                            if (input.files?.[0]) {
                                await uploadLatent(this, input.files[0]);
                            }
                        } catch (error) {
                            console.error("H3 latent upload failed", error);
                            alert(error.message ?? String(error));
                        } finally {
                            input.remove();
                        }
                    },
                    { once: true },
                );
                input.click();
            };
            this.addWidget("button", "upload_latent", "Upload / drag .latent", chooseFile);

            const libraryWidget = this.widgets?.find(
                (candidate) => candidate.name === "library_file",
            );
            const uploadedWidget = this.widgets?.find(
                (candidate) => candidate.name === "uploaded_file",
            );
            if (libraryWidget && uploadedWidget) {
                const previousLibraryCallback = libraryWidget.callback;
                libraryWidget.callback = function (value) {
                    // A deliberate library selection must take precedence over an
                    // earlier upload; otherwise the hidden-looking STRING silently
                    // keeps loading the old dragged file.
                    uploadedWidget.value = "";
                    uploadedWidget.callback?.("");
                    return previousLibraryCallback?.apply(this, arguments);
                };
            }

            const previousOnDragOver = this.onDragOver;
            this.onDragOver = function (event) {
                if (event.dataTransfer?.types?.includes("Files")) {
                    event.preventDefault();
                    return true;
                }
                return previousOnDragOver?.call(this, event) ?? false;
            };

            const previousOnDragDrop = this.onDragDrop;
            this.onDragDrop = async function (event) {
                const file = [...(event.dataTransfer?.files ?? [])].find((candidate) =>
                    candidate.name.toLowerCase().endsWith(".latent"),
                );
                if (!file) {
                    return previousOnDragDrop?.call(this, event) ?? false;
                }
                event.preventDefault();
                event.stopPropagation();
                try {
                    await uploadLatent(this, file);
                    return true;
                } catch (error) {
                    console.error("H3 latent upload failed", error);
                    alert(error.message ?? String(error));
                    return false;
                }
            };
        };
    },
});
