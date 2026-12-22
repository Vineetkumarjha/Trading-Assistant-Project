/* Thin wrapper around the backend API. Set window.NRD_API_BASE before this script to use another host. */
const API = (window.NRD_API_BASE || '') + '/api';
async function req(path, opts) {
  const r = await fetch(API + path, opts);
  if (!r.ok) { const e = new Error(r.status + ' ' + path); e.status = r.status; throw e; }
  return r.json();
}
const api = {
  ranking: h => req('/ranking?horizon=' + h),
  regime: () => req('/regime'),
  forecastList: () => req('/forecast'),
  forecast: s => req('/forecast/' + encodeURIComponent(s)),
  syncStatus: () => req('/sync/status'),
  runSync: token => req('/sync/run', { method: 'POST', headers: token ? { 'X-Admin-Token': token } : {} })
};
