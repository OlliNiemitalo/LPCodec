/** @param {URL} url */
export async function readFileUrl(url) {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch ${url} (${resp.status} ${resp.statusText})`);
  }
  return new Uint8Array(await resp.arrayBuffer());
}
