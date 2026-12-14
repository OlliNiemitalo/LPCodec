import { readFile } from "node:fs/promises";

/** @param {URL} url */
export async function readFileUrl(url) {
  return readFile(url);
}
