const { app, BrowserWindow, dialog, ipcMain, nativeImage, session, shell, screen } = require('electron')
const { spawn } = require('node:child_process')
const fs = require('node:fs')
const path = require('node:path')
const { setTimeout: wait } = require('node:timers/promises')
const { checkExport, dragFile, logo } = require('./files.cjs')

app.setName('Drumform')
app.setAppUserModelId('org.drumform.studio')
const port = Number(app.commandLine.getSwitchValue('port') || 8788)
const origin = 'http://127.0.0.1:' + port
const url = origin + '/'
let win,
  child,
  owned = false,
  quitting = false

async function healthy() {
  try {
    const response = await fetch(url + 'api/status', { redirect: 'error', signal: AbortSignal.timeout(900) })
    return response.ok && (await response.json()).service === 'drumform-studio-v1'
  } catch {
    return false
  }
}

function engineCommand() {
  // An optional launcher for a split installation (e.g. Windows and WSL).
  // It is supplied by the local operator at startup, never by the renderer.
  const launch = app.commandLine.getSwitchValue('engine-command')
  if (launch) {
    const command = JSON.parse(fs.readFileSync(launch, 'utf8'))
    if (
      !Array.isArray(command) ||
      !command.length ||
      !command.every((x) => typeof x === 'string') ||
      !path.isAbsolute(command[0])
    )
      throw Error('Invalid local engine command')
    return command
  }
  const python = path.resolve(
    __dirname,
    '..',
    '.venv',
    process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python'
  )
  if (!fs.existsSync(python))
    throw Error('Run drumform studio in the model environment, then open this window again.')
  return [python, '-m', 'drumform', 'studio', '--port', String(port)]
}

async function connect() {
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw Error('Choose a valid local port.')
  if (await healthy()) return
  const [exe, ...args] = engineCommand()
  child = spawn(exe, args, { windowsHide: true, shell: false, stdio: 'ignore' })
  let error
  child.once('error', (e) => {
    error = e
  })
  for (let i = 0; i < 120; i++) {
    if (error || child.exitCode != null || child.signalCode)
      throw Error(
        'The local engine exited during startup. Run drumform studio in a terminal to check the model and device.'
      )
    await wait(225)
    if (await healthy()) {
      owned = true
      return
    }
  }
  throw Error('Drumform could not reach its local engine. Check the port and Python environment.')
}

function fromWindow(event) {
  return (
    win &&
    !win.isDestroyed() &&
    event.sender === win.webContents &&
    event.senderFrame === win.webContents.mainFrame &&
    event.senderFrame.url === url
  )
}

function files(badge) {
  const folder = () => path.join(app.getPath('music'), 'Drumform')
  ipcMain.on('wave-drag', (event, name, data) => {
    if (!fromWindow(event)) return
    try {
      const file = dragFile(folder(), name, data)
      event.sender.startDrag({ file, icon: badge.resize({ width: 34, height: 34 }) })
    } catch {
      event.sender.send('drag-error', 'Could not drag the file. Try Save WAV or check your Music folder.')
    }
  })
  ipcMain.on('open-drag-folder', (event) => {
    if (!fromWindow(event)) return
    try {
      const dir = folder()
      fs.mkdirSync(dir, { recursive: true })
      shell.openPath(dir)
    } catch {
      event.sender.send('drag-error', 'Cannot open the Music folder.')
    }
  })
  ipcMain.handle('wave-save', async (event, name, data) => {
    if (!fromWindow(event)) return { saved: false }
    try {
      const bytes = checkExport(name, data)
      const ext = path.extname(name).slice(1)
      const answer = await dialog.showSaveDialog(win, {
        title: ext === 'wav' ? 'Save WAV' : 'Save preset',
        defaultPath: name,
        filters: [{ name: ext === 'wav' ? 'WAV audio' : 'Drumform preset', extensions: [ext] }],
        properties: ['createDirectory', 'showOverwriteConfirmation'],
      })
      if (answer.canceled || !answer.filePath) return { saved: false }
      if (path.extname(answer.filePath).toLowerCase() !== '.' + ext)
        return { error: 'Choose a .' + ext + ' filename.' }
      await fs.promises.writeFile(answer.filePath, bytes)
      return { saved: true }
    } catch {
      return { error: 'Could not save this file. Choose a writable folder.' }
    }
  })
}

async function open() {
  const badge = logo(nativeImage)
  const size = screen.getPrimaryDisplay().workAreaSize
  const ses = session.defaultSession
  ses.setPermissionRequestHandler((_wc, _permission, cb) => cb(false))
  ses.setPermissionCheckHandler(() => false)
  ses.webRequest.onBeforeRequest((details, cb) => {
    const local = details.url.startsWith(url)
    cb({ cancel: !local && !details.url.startsWith('data:') })
  })
  win = new BrowserWindow({
    width: Math.min(size.width, 1320),
    height: Math.min(size.height, 900),
    minWidth: 760,
    minHeight: 600,
    backgroundColor: '#ffffff',
    title: 'Drumform',
    icon: badge,
    autoHideMenuBar: true,
    show: false,
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      sandbox: true,
      contextIsolation: true,
      nodeIntegration: false,
      webSecurity: true,
      spellcheck: false,
      navigateOnDragDrop: false,
    },
  })
  win.removeMenu()
  win.webContents.setWindowOpenHandler(() => ({ action: 'deny' }))
  win.webContents.on('will-navigate', (e, to) => {
    if (to !== url) e.preventDefault()
  })
  win.webContents.on('will-attach-webview', (e) => e.preventDefault())
  files(badge)
  await connect()
  if (win.isDestroyed()) return
  await win.loadURL(url)
  if (!win.isDestroyed()) win.show()
}

if (!app.requestSingleInstanceLock()) app.quit()
else {
  app.on('second-instance', () => {
    if (!win || win.isDestroyed()) return
    if (win.isMinimized()) win.restore()
    win.show()
    win.focus()
  })
  app.on('window-all-closed', () => app.quit())
  app.on('before-quit', (event) => {
    if (quitting || !owned || !child || child.exitCode != null || child.signalCode) return
    event.preventDefault()
    quitting = true
    fetch(url + 'api/stop', {
      method: 'POST',
      redirect: 'error',
      headers: {
        'X-Drumform': 'studio-v1',
        'Content-Type': 'application/json',
      },
      body: '{}',
      signal: AbortSignal.timeout(1500),
    })
      .catch(() => {})
      .finally(() => app.quit())
  })
  app
    .whenReady()
    .then(open)
    .catch((e) => {
      dialog.showErrorBox('Drumform', e.message)
      app.quit()
    })
}
