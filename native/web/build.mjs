import { readFile, writeFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import { resolve } from 'node:path'
import { build } from 'esbuild'

const here = fileURLToPath(new URL('.', import.meta.url))
const site = resolve(here, '../../src/drumform/studio/web')
const read = (path) => readFile(path,'utf8')
const bundle = await build({
  bundle:true, write:false, format:'iife', minify:true, platform:'browser', target:['chrome109','safari16.4'],
  entryPoints:[resolve(here,'entry.js')], charset:'ascii', legalComments:'inline'
})
let html = await read(resolve(site,'index.html'))
const styles = await Promise.all([resolve(site,'studio.css'),resolve(site,'cove.css'),resolve(here,'native.css')].map(read))
let css = styles.join('\n')
for (const font of ['manrope','plex-mono']) {
  const file = font + '.woff2'
  const base64 = (await readFile(resolve(site,file))).toString('base64')
  css = css.replaceAll(file,'data:font/woff2;base64,'+base64)
}
const policy = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; font-src data:; base-uri 'none'; form-action 'none'"
html = html.replace(/<link rel="icon"[\s\S]*?<\/script>/, () =>
    '<meta http-equiv="Content-Security-Policy" content="'+policy+'"><style>'+css+'</style>')
  .replace(/<h3>Agents<\/h3>[\s\S]*?<h3>Files<\/h3>/,'<h3>Files</h3>')
  .replace('</body>', await read(resolve(here,'model.html')) + '\n</body>')
  .replace('</body>', () => '<script>'+bundle.outputFiles[0].text+'</script>\n</body>')
if (html.includes('type="module"') || !html.includes('drumformReply') || html.length > 960000)
  throw Error('Studio entry or size changed. Check the embedded WebView document.')
const parts = html.match(/[\s\S]{1,3500}/gu)
const source = [
  '#include <string>',
  'namespace studio { const std::string& document() {',
  '  static const std::string html = [] { std::string value;',
  ...parts.map(p => '    value += R"drumform('+p+')drumform";'),
  '    return value; }();',
  '  return html;',
  '} }',
].join('\n')
await writeFile(process.argv[2],source,'utf8')
if (process.argv[3]) await writeFile(process.argv[3],html,'utf8')
