const { contextBridge, ipcRenderer } = require('electron')
if (process.isMainFrame) {
  contextBridge.exposeInMainWorld('drumform', {
    startDrag: (name, bytes) => ipcRenderer.send('wave-drag', name, bytes),
    onDragError: (callback) => {
      ipcRenderer.on('drag-error', (_event, message) => callback(message))
    },
    save: (name, bytes) => ipcRenderer.invoke('wave-save', name, bytes),
    openFolder: () => ipcRenderer.send('open-drag-folder'),
  })
}
