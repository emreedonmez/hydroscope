import { createServer } from 'node:http'
import { createReadStream, statSync } from 'node:fs'
import { resolve, sep } from 'node:path'
import { URL } from 'node:url'

const root = resolve('dist')
const mime = {
  '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css',
  '.json': 'application/json', '.woff2': 'font/woff2',
}
createServer((request, response) => {
  const path = new URL(request.url, 'http://localhost').pathname
  const prefix = '/hydroscope/'
  if (path.startsWith(prefix)) {
    const file = resolve(root, path.slice(prefix.length) || 'index.html')
    try {
      if (file.startsWith(root + sep) && statSync(file).isFile()) {
        response.writeHead(200, { 'Content-Type': mime[file.slice(file.lastIndexOf('.'))] || 'application/octet-stream' })
        createReadStream(file).pipe(response)
        return
      }
    } catch { /* An absent build file returns 404. */ }
  }
  response.writeHead(404).end()
}).listen(4173, '127.0.0.1')
