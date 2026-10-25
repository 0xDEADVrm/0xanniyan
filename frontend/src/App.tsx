import { useEffect, useState } from 'react';
import type { ReactNode } from 'react';
import {
  Activity, AlertTriangle, ArrowDownToLine, ArrowRight, BadgeCheck, Check, CheckCircle2,
  ChevronDown, Clock3, FileAudio, FileCheck2, FileImage, FileSearch, FileVideo, Fingerprint, GitCompareArrows,
  History, Link2, LoaderCircle, LockKeyhole, Menu, Plus, RefreshCw, ScanSearch, ShieldAlert,
  ShieldCheck, UploadCloud, XCircle, KeyRound, LogOut,
} from 'lucide-react';
import {
  AuthError, analyzeEvidence, createCorrelation, getApiKey, getFindings, getHealth, listEvidence, setApiKey, uploadEvidence,
  verifyAudit, verifyEvidence,
} from './api';
import type {
  AcquisitionResponse, AuditVerification, CorrelationResponse, EvidenceIntegrityResponse, Finding,
} from './types';

type EvidenceItem = AcquisitionResponse & {
  integrity?: EvidenceIntegrityResponse;
  findings?: Finding[];
  kind?: string;
  findingsSha?: string;
  analysisSeq?: number;
  busy?: 'verify' | 'analyze' | null;
  error?: string;
};
type Tab = 'evidence' | 'correlation' | 'audit';

const localDateInput = () => { const d = new Date(); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`; };
const fmtBytes = (n: number) => n < 1024 ? `${n} B` : n < 1024 ** 2 ? `${(n / 1024).toFixed(1)} KB` : `${(n / 1024 ** 2).toFixed(2)} MB`;
const shortHash = (s: string) => `${s.slice(0, 12)}…${s.slice(-8)}`;
const dateTime = (s: string) => { try { return new Date(s).toLocaleString(); } catch { return s; } };
const outcomeLabel: Record<string, string> = {
  temporally_consistent: 'Temporally consistent',
  contradiction_candidate: 'Contradiction candidate',
  not_comparable: 'Not comparable',
};
const statusLabel: Record<string, string> = {
  suspicious_indicator: 'Suspicious indicator', inconsistency: 'Inconsistency',
  no_anomaly_detected: 'No anomaly detected', inconclusive: 'Inconclusive',
};

export default function App() {
  const [tab, setTab] = useState<Tab>('evidence');
  const [items, setItems] = useState<EvidenceItem[]>([]);
  const [uploading, setUploading] = useState(false);
  const [globalError, setGlobalError] = useState('');
  const [health, setHealth] = useState<'checking' | 'online' | 'offline'>('checking');
  const [dragging, setDragging] = useState(false);
  const [selected, setSelected] = useState<string | null>(null);
  const [pairTouched, setPairTouched] = useState(false);
  const [subjectId, setSubjectId] = useState('');
  const [referenceId, setReferenceId] = useState('');
  const [hasLink, setHasLink] = useState(true);
  const [linkRelation, setLinkRelation] = useState<'captured_during' | 'same_instant'>('captured_during');
  const [linkBasis, setLinkBasis] = useState('Analyst asserts both items relate to the same recorded event.');
  const [assertedBy, setAssertedBy] = useState('Case analyst');
  const [subjectClock, setSubjectClock] = useState('Phone / camera clock');
  const [referenceClock, setReferenceClock] = useState('DVR overlay clock');
  const [subjectSync, setSubjectSync] = useState(true);
  const [referenceSync, setReferenceSync] = useState(true);
  const [syncReference, setSyncReference] = useState('NTP');
  const [subjectUncertainty, setSubjectUncertainty] = useState('0.5');
  const [referenceUncertainty, setReferenceUncertainty] = useState('0.5');
  const [subjectOffset, setSubjectOffset] = useState('0');
  const [referenceOffset, setReferenceOffset] = useState('0');
  const [assumedDate, setAssumedDate] = useState(localDateInput);
  const [tolerance, setTolerance] = useState('0');
  const [correlating, setCorrelating] = useState(false);
  const [correlation, setCorrelation] = useState<CorrelationResponse | null>(null);
  const [needKey, setNeedKey] = useState(false);
  const [keyInput, setKeyInput] = useState('');
  const [authTick, setAuthTick] = useState(0);
  const [audit, setAudit] = useState<AuditVerification | null>(null);
  const [auditLoading, setAuditLoading] = useState(false);

  useEffect(() => {
    listEvidence().then(async list => {
      const restored: EvidenceItem[] = await Promise.all(list.map(async rec => {
        const item: EvidenceItem = { ...rec, busy: null };
        if (rec.analysis_status === 'complete') {
          try { const f = await getFindings(rec.evidence_id); item.findings = f.findings; item.kind = f.kind; item.findingsSha = f.findings_sha256; item.analysisSeq = f.audit_sequence; } catch { /* leave unanalysed */ }
        }
        return item;
      }));
      setItems(prev => prev.length ? prev : restored);
    }).catch(err => { if (err instanceof AuthError) setNeedKey(true); /* otherwise API offline: the health pill says so */ });
  }, [authTick]);
  useEffect(() => { getHealth().then(h => { setHealth('online'); if (h.auth === 'required' && !getApiKey()) setNeedKey(true); }).catch(() => setHealth('offline')); }, [authTick]);
  useEffect(() => {
    if (!selected && items.length) setSelected(items[0].evidence_id);
    if (!pairTouched) {  // until the analyst chooses, suggest: subject = newest photo, reference = newest video
      const photo = items.find(x => x.media_type.startsWith('image/'));
      const video = items.find(x => x.media_type.startsWith('video/'));
      const subj = photo ?? items[0];
      const ref = video && video !== subj ? video : items.find(x => x !== subj);
      if (subj && subj.evidence_id !== subjectId) setSubjectId(subj.evidence_id);
      if (ref && ref.evidence_id !== referenceId) setReferenceId(ref.evidence_id);
    }
  }, [items, selected, subjectId, referenceId, pairTouched]);

  const selectedItem = items.find(x => x.evidence_id === selected);
  const totalBytes = items.reduce((sum, x) => sum + x.size_bytes, 0);
  const analyzedCount = items.filter(x => x.findings).length;
  const canCorrelate = subjectId && referenceId && subjectId !== referenceId;

  async function handleFiles(files: FileList | File[]) {
    const list = Array.from(files);
    if (!list.length) return;
    setGlobalError(''); setUploading(true);
    for (const file of list) {
      try {
        const result = await uploadEvidence(file);
        const item: EvidenceItem = { ...result, integrity: undefined, findings: undefined, busy: null };
        setItems(prev => [item, ...prev]); setSelected(result.evidence_id);
      } catch (err) { setGlobalError(err instanceof Error ? `${file.name}: ${err.message}` : `${file.name}: upload failed`); }
    }
    setUploading(false);
  }

  async function checkIntegrity(id: string) {
    setItems(prev => prev.map(x => x.evidence_id === id ? { ...x, busy: 'verify', error: undefined } : x));
    try {
      const integrity = await verifyEvidence(id);
      setItems(prev => prev.map(x => x.evidence_id === id ? { ...x, integrity, busy: null } : x));
    } catch (err) {
      setItems(prev => prev.map(x => x.evidence_id === id ? { ...x, busy: null, error: err instanceof Error ? err.message : 'Verification failed' } : x));
    }
  }

  async function runAnalysis(id: string) {
    setItems(prev => prev.map(x => x.evidence_id === id ? { ...x, busy: 'analyze', error: undefined } : x));
    try {
      const result = await analyzeEvidence(id);
      setItems(prev => prev.map(x => x.evidence_id === id ? { ...x, findings: result.findings, kind: result.kind, findingsSha: result.findings_sha256, analysisSeq: result.audit_sequence, busy: null } : x));
    } catch (err) {
      setItems(prev => prev.map(x => x.evidence_id === id ? { ...x, busy: null, error: err instanceof Error ? err.message : 'Analysis failed' } : x));
    }
  }

  async function runCorrelation() {
    if (!canCorrelate) return;
    setCorrelating(true); setGlobalError(''); setCorrelation(null);
    const clock = (id: string, name: string, synced: boolean, uncertainty: string, offset: string) => ({
      clock_id: id, description: name, utc_offset_minutes: offset === '' ? null : Number(offset),
      uncertainty_s: synced && uncertainty !== '' ? Number(uncertainty) : null,
      synchronized_to: synced ? syncReference.trim() || null : null, asserted_by: assertedBy.trim() || 'Case analyst',
    });
    const payload = {
      subject_evidence_id: subjectId, reference_evidence_id: referenceId,
      link: hasLink ? {
        link_id: `LINK-${Date.now()}`, subject_evidence_id: subjectId, reference_evidence_id: referenceId,
        relation: linkRelation, asserted_by: assertedBy.trim() || 'Case analyst', basis: linkBasis.trim(),
      } : null,
      subject_clock: clock('SUBJECT-CLOCK', subjectClock, subjectSync, subjectUncertainty, subjectOffset),
      reference_clock: clock('REFERENCE-CLOCK', referenceClock, referenceSync, referenceUncertainty, referenceOffset),
      assumed_date: assumedDate || null, stated_tolerance_s: Number(tolerance || 0),
    };
    try {
      const result = await createCorrelation(payload);
      setCorrelation(result);
      setTab('correlation');
    } catch (err) { setGlobalError(err instanceof Error ? err.message : 'Correlation failed'); }
    finally { setCorrelating(false); }
  }

  async function runAuditVerification() {
    setAuditLoading(true); setGlobalError('');
    try { setAudit(await verifyAudit()); }
    catch (err) { setGlobalError(err instanceof Error ? err.message : 'Audit verification failed'); }
    finally { setAuditLoading(false); }
  }

  function submitKey() { setApiKey(keyInput.trim()); setKeyInput(''); setNeedKey(false); setGlobalError(''); setAuthTick(t => t + 1); }
  function lock() { setApiKey(''); setItems([]); setSelected(null); setNeedKey(true); }

  const findingCount = items.reduce((sum, x) => sum + (x.findings?.length ?? 0), 0);

  if (needKey) return <div className="login-wrap"><form className="login-card" onSubmit={e => { e.preventDefault(); if (keyInput.trim()) submitKey(); }}>
    <div className="brand-mark"><KeyRound size={22}/></div>
    <div><h1>Unlock the workspace</h1><p>The backend requires an API key. It is printed in the terminal where the server started (or set in <code>ECHOFORENSICS_API_KEY</code>). It is kept only for this browser tab.</p></div>
    {getApiKey() && <div className="inline-error">The saved key was rejected. Check it and try again.</div>}
    <input className="login-input" type="password" autoFocus autoComplete="off" placeholder="API key" value={keyInput} onChange={e => setKeyInput(e.target.value)}/>
    <button type="submit" className="button button-primary w-full" disabled={!keyInput.trim()}><KeyRound size={16}/> Unlock</button>
  </form></div>;

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark"><Fingerprint size={23}/></div><div><strong>ECHO<span>FORENSICS</span></strong><small>Evidence integrity platform</small></div></div>
      <div className="workspace-label">WORKSPACE</div>
      <nav className="side-nav" aria-label="Main navigation">
        <button className={tab === 'evidence' ? 'nav-item active' : 'nav-item'} onClick={() => setTab('evidence')}><FileSearch size={17}/> Evidence <span className="nav-count">{items.length}</span></button>
        <button className={tab === 'correlation' ? 'nav-item active' : 'nav-item'} onClick={() => setTab('correlation')}><GitCompareArrows size={17}/> Correlation</button>
        <button className={tab === 'audit' ? 'nav-item active' : 'nav-item'} onClick={() => setTab('audit')}><History size={17}/> Audit trail</button>
      </nav>
      <div className="sidebar-bottom">
        <div className="secure-note"><ShieldCheck size={17}/><div><b>Integrity first</b><span>Hashes and findings are verified against the recorded audit trail.</span></div></div>
        <div className="sidebar-version"><span className="version-dot"/> ECHOFORENSICS 2.0 <span>v0.1</span></div>
      </div>
    </aside>

    <main className="main-area">
      <header className="topbar"><div className="mobile-brand"><Fingerprint size={20}/> ECHOFORENSICS</div><div className="breadcrumb">Workspace <span>/</span> {tab === 'evidence' ? 'Evidence review' : tab === 'correlation' ? 'Cross-modal correlation' : 'Audit verification'}</div><div className="topbar-right"><span className={`api-pill ${health}`}><i/> API {health === 'checking' ? 'checking' : health}</span><button className="icon-button" title="Lock (forget the API key)" onClick={lock}><LogOut size={16}/></button><button className="icon-button" title="Refresh API status" onClick={() => getHealth().then(() => setHealth('online')).catch(() => setHealth('offline'))}><RefreshCw size={16}/></button></div></header>
      <div className="page-content">
        <div className="page-heading"><div><div className="eyebrow">DIGITAL EVIDENCE AUTHENTICITY & INTEGRITY</div><h1>{tab === 'evidence' ? 'Evidence workspace' : tab === 'correlation' ? 'Cross-modal correlation' : 'Audit verification'}</h1><p>{tab === 'evidence' ? 'Acquire files, verify their integrity, and inspect measured forensic findings.' : tab === 'correlation' ? 'Compare linked evidence observations without turning discrepancies into tampering verdicts.' : 'Verify the recorded event chain and review evidence integrity checks.'}</p></div><div className="page-actions"><span className="privacy-label"><LockKeyhole size={14}/> Local API connection</span></div></div>

        {globalError && <div className="alert alert-error"><AlertTriangle size={18}/><span>{globalError}</span><button onClick={() => setGlobalError('')} aria-label="Dismiss error"><XCircle size={17}/></button></div>}

        <section className="stats-grid">
          <Stat icon={<FileCheck2 size={18}/>} label="Evidence items" value={String(items.length).padStart(2, '0')} detail="Acquired in this session"/>
          <Stat icon={<ScanSearch size={18}/>} label="Analyzed items" value={String(analyzedCount).padStart(2, '0')} detail={`${findingCount} findings recorded`}/>
          <Stat icon={<Fingerprint size={18}/>} label="Evidence volume" value={fmtBytes(totalBytes)} detail="Original uploads"/>
          <Stat icon={<ShieldCheck size={18}/>} label="API status" value={health === 'online' ? 'Online' : health === 'offline' ? 'Offline' : 'Checking'} detail="Backend connectivity" tone={health === 'online' ? 'good' : health === 'offline' ? 'bad' : 'neutral'}/>
        </section>

        {tab === 'evidence' && <div className="evidence-layout">
          <section className="panel evidence-panel">
            <div className="panel-header"><div><h2>Evidence registry</h2><p>Files are hashed on acquisition and stored under generated names.</p></div><label className={`button button-primary ${uploading ? 'disabled' : ''}`}><UploadCloud size={16}/>{uploading ? 'Uploading…' : 'Add evidence'}<input type="file" multiple accept="image/jpeg,image/png,video/mp4,video/x-msvideo,video/x-matroska,audio/wav,audio/x-wav,audio/mpeg,.mp4,.avi,.mkv,.jpg,.jpeg,.png,.wav,.mp3,.m4a,.aac,.ogg,.flac" disabled={uploading || health !== 'online'} onChange={e => { if (e.target.files) void handleFiles(e.target.files); e.currentTarget.value = ''; }}/></label></div>
            <div className={`dropzone ${dragging ? 'dragging' : ''}`} onDragOver={e => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={e => { e.preventDefault(); setDragging(false); if (e.dataTransfer.files.length) void handleFiles(e.dataTransfer.files); }}>
              <div className="drop-icon"><ArrowDownToLine size={21}/></div><div><b>Drop evidence files here</b><span>JPEG, PNG, MP4, AVI, MKV or audio (WAV, MP3, M4A) · API upload limit applies</span></div><span className="drop-or">OR</span><label className="button button-secondary button-small">Browse files<input type="file" multiple accept="image/jpeg,image/png,video/mp4,video/x-msvideo,video/x-matroska,audio/wav,audio/x-wav,audio/mpeg,.mp4,.avi,.mkv,.jpg,.jpeg,.png,.wav,.mp3,.m4a,.aac,.ogg,.flac" disabled={uploading || health !== 'online'} onChange={e => { if (e.target.files) void handleFiles(e.target.files); e.currentTarget.value = ''; }}/></label>
            </div>
            <div className="registry-toolbar"><span>{items.length} {items.length === 1 ? 'item' : 'items'}</span><span className="muted">Newest first · restored from the backend on reload</span></div>
            {items.length === 0 ? <div className="empty-state"><div className="empty-graphic"><UploadCloud size={28}/></div><h3>No evidence acquired yet</h3><p>Upload a CCTV clip and an image to begin the analysis workflow.</p></div> : <div className="evidence-list">{items.map(item => <button key={item.evidence_id} className={`evidence-row ${selected === item.evidence_id ? 'selected' : ''}`} onClick={() => setSelected(item.evidence_id)}>
              <div className={`file-icon ${item.media_type.startsWith('video/') ? 'video' : 'image'}`}>{item.media_type.startsWith('video/') ? <FileVideo size={19}/> : item.media_type.startsWith('audio/') ? <FileAudio size={19}/> : <FileImage size={19}/>}</div><div className="file-main"><b>{item.original_filename}</b><span>{item.evidence_id}</span><code>{shortHash(item.sha256)}</code></div><div className="file-meta"><span>{fmtBytes(item.size_bytes)}</span><span>{dateTime(item.acquired_at)}</span></div><div className="row-status">{item.integrity ? <span className={`tiny-status ${item.integrity.intact ? 'good' : 'bad'}`}>{item.integrity.intact ? 'Verified' : 'Mismatch'}</span> : item.findings ? <span className="tiny-status info">Analyzed</span> : <span className="tiny-status neutral">Pending</span>}<ChevronDown size={15}/></div>
            </button>)}</div>}
          </section>

          <section className="panel detail-panel">
            <div className="panel-header"><div><h2>Evidence details</h2><p>Integrity status and analysis output</p></div><Fingerprint size={20} className="header-icon"/></div>
            {!selectedItem ? <div className="empty-detail"><FileSearch size={28}/><p>Select an evidence item to inspect details.</p></div> : <>
              <div className="detail-file"><div className={`file-icon large ${selectedItem.media_type.startsWith('video/') ? 'video' : 'image'}`}>{selectedItem.media_type.startsWith('video/') ? <FileVideo size={23}/> : selectedItem.media_type.startsWith('audio/') ? <FileAudio size={23}/> : <FileImage size={23}/>}</div><div><h3>{selectedItem.original_filename}</h3><span>{selectedItem.kind ? `${selectedItem.kind.toUpperCase()} evidence` : selectedItem.media_type}</span></div></div>
              <DetailField label="Evidence ID" value={selectedItem.evidence_id}/><DetailField label="SHA-256" value={selectedItem.sha256} mono/><DetailField label="Size" value={fmtBytes(selectedItem.size_bytes)}/><DetailField label="Acquired at" value={dateTime(selectedItem.acquired_at)}/><DetailField label="Acquisition audit sequence" value={String(selectedItem.audit_sequence)}/>
              <div className="integrity-card"><div className="integrity-card-head"><span className="integrity-icon"><ShieldCheck size={17}/></span><div><b>Stored-file integrity</b><span>{selectedItem.integrity ? (selectedItem.integrity.intact ? 'Hash matches acquisition record' : 'Stored bytes differ from expected hash') : 'Not checked in this session'}</span></div></div>{selectedItem.integrity && <div className={`integrity-result ${selectedItem.integrity.intact ? 'good' : 'bad'}`}>{selectedItem.integrity.intact ? <CheckCircle2 size={15}/> : <ShieldAlert size={15}/>} {selectedItem.integrity.status.replace('_', ' ')}</div>}</div>
              {selectedItem.error && <div className="inline-error">{selectedItem.error}</div>}
              <div className="detail-actions"><button className="button button-secondary" disabled={!!selectedItem.busy || health !== 'online'} onClick={() => void checkIntegrity(selectedItem.evidence_id)}>{selectedItem.busy === 'verify' ? <LoaderCircle className="spin" size={16}/> : <ShieldCheck size={16}/>} Verify integrity</button><button className="button button-primary" disabled={!!selectedItem.busy || health !== 'online'} onClick={() => void runAnalysis(selectedItem.evidence_id)}>{selectedItem.busy === 'analyze' ? <LoaderCircle className="spin" size={16}/> : <ScanSearch size={16}/>} Run analysis</button></div>
              {selectedItem.findings && <><div className="findings-heading"><h3>Findings <span>{selectedItem.findings.length}</span></h3><span className="muted">Audit seq. {selectedItem.analysisSeq ?? '—'}</span></div><div className="findings-list">{selectedItem.findings.map(f => <FindingCard key={f.finding_id} finding={f}/>)}</div></>}
            </>}
          </section>
        </div>}

        {tab === 'correlation' && <div className="correlation-layout">
          <section className="panel form-panel"><div className="panel-header"><div><h2>Correlation setup</h2><p>Every link and clock statement is an analyst assertion, not independently verified truth.</p></div><GitCompareArrows size={20} className="header-icon"/></div>
            {items.length < 2 && <div className="alert alert-info"><Activity size={17}/><span>Acquire at least two evidence items (ideally one video and one image) to correlate.</span></div>}
            <div className="form-section-title"><span>01</span><div><b>Evidence relationship</b><small>Select the two evidence records to compare.</small></div></div>
            <div className="form-grid"><Field label="Subject: the item being checked (e.g. the photo)"><select value={subjectId} onChange={e => { setPairTouched(true); setSubjectId(e.target.value); }}><option value="">Select evidence…</option>{items.map(i => <option key={i.evidence_id} value={i.evidence_id}>{i.original_filename} · {i.evidence_id.slice(-8)}</option>)}</select></Field><Field label="Reference: the recording that gives the time span (e.g. CCTV clip)"><select value={referenceId} onChange={e => { setPairTouched(true); setReferenceId(e.target.value); }}><option value="">Select evidence…</option>{items.map(i => <option key={i.evidence_id} value={i.evidence_id}>{i.original_filename} · {i.evidence_id.slice(-8)}</option>)}</select></Field></div>
            <label className="toggle-line"><input type="checkbox" checked={hasLink} onChange={e => setHasLink(e.target.checked)}/><span><b>Assert an explicit event link</b><small>Turn off to test the honest “not comparable” outcome.</small></span></label>
            {hasLink && <><div className="form-grid"><Field label="Relationship"><select value={linkRelation} onChange={e => setLinkRelation(e.target.value as typeof linkRelation)}><option value="captured_during">Captured during the same event</option><option value="same_instant">Captured at the same instant</option></select></Field><Field label="Asserted by"><input value={assertedBy} onChange={e => setAssertedBy(e.target.value)} placeholder="Case analyst"/></Field></div><Field label="Basis for linking these items"><textarea value={linkBasis} onChange={e => setLinkBasis(e.target.value)} rows={2} placeholder="Explain the case-record basis for this relationship."/></Field></>}
            <div className="form-section-title spaced"><span>02</span><div><b>Clock assumptions</b><small>Set synchronization assertions and uncertainty for each source.</small></div></div>
            <div className="form-grid"><ClockFields title="Subject clock (photo / camera)" name={subjectClock} setName={setSubjectClock} synced={subjectSync} setSynced={setSubjectSync} uncertainty={subjectUncertainty} setUncertainty={setSubjectUncertainty} offset={subjectOffset} setOffset={setSubjectOffset}/><ClockFields title="Reference clock (CCTV / DVR)" name={referenceClock} setName={setReferenceClock} synced={referenceSync} setSynced={setReferenceSync} uncertainty={referenceUncertainty} setUncertainty={setReferenceUncertainty} offset={referenceOffset} setOffset={setReferenceOffset}/></div>
            <div className="form-grid"><Field label="Shared clock reference"><input value={syncReference} onChange={e => setSyncReference(e.target.value)} placeholder="e.g. NTP / case reference"/></Field><Field label="Assumed date for time-only overlay"><input type="date" value={assumedDate} onChange={e => setAssumedDate(e.target.value)}/></Field></div>
            <div className="form-grid"><Field label="Stated tolerance (seconds)"><input type="number" min="0" step="0.5" value={tolerance} onChange={e => setTolerance(e.target.value)}/></Field><div className="form-note"><Clock3 size={16}/><span>Total allowed tolerance = clock uncertainties ({(subjectSync && referenceSync ? Number(subjectUncertainty || 0) + Number(referenceUncertainty || 0) : 0).toFixed(1)} s) + stated tolerance ({Number(tolerance || 0).toFixed(1)} s). Clock offset, synchronization and event-link details are assertions; the engine cannot verify them.</span></div></div>
            <button className="button button-primary run-correlation" disabled={!canCorrelate || correlating || health !== 'online' || (hasLink && !linkBasis.trim())} onClick={() => void runCorrelation()}>{correlating ? <LoaderCircle className="spin" size={17}/> : <GitCompareArrows size={17}/>} Run correlation <ArrowRight size={16}/></button>
          </section>
          <section className="panel result-panel"><div className="panel-header"><div><h2>Correlation result</h2><p>Measured observations and their limitations</p></div><div className="result-mark"><GitCompareArrows size={20}/></div></div>
            {!correlation ? <div className="empty-state result-empty"><div className="empty-graphic"><GitCompareArrows size={27}/></div><h3>Awaiting correlation</h3><p>Choose two evidence items and run the comparison to inspect the result and supporting observations.</p><div className="outcome-legend"><span><i className="legend-dot green"/> Consistent</span><span><i className="legend-dot amber"/> Contradiction candidate</span><span><i className="legend-dot grey"/> Not comparable</span></div></div> : <CorrelationDisplay data={correlation}/>}
          </section>
        </div>}

        {tab === 'audit' && <div className="audit-layout"><section className="panel audit-panel"><div className="panel-header"><div><h2>Audit chain verification</h2><p>Check the local audit log and its signed checkpoint against the configured trust material.</p></div><ShieldCheck size={22} className="header-icon"/></div><div className="audit-hero"><div className="audit-hero-icon"><Fingerprint size={28}/></div><div><h3>Verify audit integrity</h3><p>This calls the backend's audit verification endpoint. It does not certify evidence authenticity or signer identity.</p></div><button className="button button-primary" onClick={() => void runAuditVerification()} disabled={auditLoading || health !== 'online'}>{auditLoading ? <LoaderCircle size={16} className="spin"/> : <ShieldCheck size={16}/>} Verify chain</button></div>{audit && <div className={`audit-result ${audit.valid ? 'good' : 'bad'}`}><div className="audit-result-icon">{audit.valid ? <CheckCircle2 size={24}/> : <XCircle size={24}/>}</div><div><b>{audit.valid ? 'Audit verification valid' : 'Audit verification failed'}</b><span>{audit.event_count} events checked. {audit.valid ? 'The recorded chain verifies against the configured checkpoint/key.' : 'Review backend verification details before relying on this log.'}</span></div><span className="result-badge">{audit.valid ? 'VALID' : 'INVALID'}</span></div>}<div className="audit-notes"><h3>Interpretation notes</h3><ul><li>A valid audit chain means the recorded events verify against the configured cryptographic material.</li><li>The trust anchor must be independently protected from the database's rollback or deletion boundary.</li><li>A hash or signature does not independently prove that the original evidence is genuine.</li><li>Use the separate stored-file verification action to compare file bytes with the acquisition hash.</li></ul></div></section></div>}

        <footer className="page-footer"><span><ShieldCheck size={14}/> Evidence-first analysis · Explainable findings · Explicit uncertainty</span><span>Prototype — not a certified forensic system</span></footer>
      </div>
    </main>
  </div>;
}

function Stat({ icon, label, value, detail, tone = 'neutral' }: { icon: ReactNode; label: string; value: string; detail: string; tone?: string }) {
  return <div className="stat-card"><div className="stat-top"><span className="stat-icon">{icon}</span><span>{label}</span></div><div className={`stat-value ${tone}`}>{value}</div><div className="stat-detail">{detail}</div></div>;
}
function DetailField({ label, value, mono = false }: { label: string; value: string; mono?: boolean }) {
  return <div className="detail-field"><span>{label}</span><b className={mono ? 'mono' : ''} title={value}>{value}</b>{mono && <button title="Copy hash" className="copy-mini" onClick={() => void navigator.clipboard?.writeText(value)}><Plus size={13}/></button>}</div>;
}
function Field({ label, children }: { label: string; children: ReactNode }) {
  return <label className="field"><span>{label}</span>{children}</label>;
}
function ClockFields({ title, name, setName, synced, setSynced, uncertainty, setUncertainty, offset, setOffset }: {
  title: string; name: string; setName: (v: string) => void; synced: boolean; setSynced: (v: boolean) => void;
  uncertainty: string; setUncertainty: (v: string) => void; offset: string; setOffset: (v: string) => void;
}) {
  return <div className="clock-card"><h4><Clock3 size={15}/>{title}</h4><Field label="Clock identifier"><input value={name} onChange={e => setName(e.target.value)} required/></Field><Field label="UTC offset (minutes; unknown = blank)"><input type="number" value={offset} onChange={e => setOffset(e.target.value)} placeholder="Unknown"/></Field><label className="toggle-line compact"><input type="checkbox" checked={synced} onChange={e => setSynced(e.target.checked)}/><span><b>Assert synchronized</b><small>To shared reference below</small></span></label><Field label="Clock uncertainty (seconds)"><input type="number" min="0" step="0.1" value={uncertainty} onChange={e => setUncertainty(e.target.value)} disabled={!synced}/></Field></div>;
}
function FindingCard({ finding }: { finding: Finding }) {
  const [expanded, setExpanded] = useState(false);
  const tone = finding.status === 'inconsistency' || finding.status === 'suspicious_indicator' ? 'amber' : finding.status === 'no_anomaly_detected' ? 'green' : 'grey';
  return <div className="finding-card"><button className="finding-head" onClick={() => setExpanded(x => !x)}><span className={`finding-dot ${tone}`}/><span className="finding-title"><b>{finding.category.replaceAll('_', ' ')}</b><small>{finding.detector} · {statusLabel[finding.status] ?? finding.status}</small></span><span className={`severity ${finding.severity}`}>{finding.severity}</span><ChevronDown className={expanded ? 'rotate' : ''} size={15}/></button>{expanded && <div className="finding-body"><b>Observations</b><ul>{finding.observations.map((x, i) => <li key={i}>{x}</li>)}</ul>{finding.location && Object.keys(finding.location).length > 0 && <><b>Location / measurements</b><pre>{JSON.stringify(finding.location, null, 2)}</pre></>}{finding.limitations.length > 0 && <><b>Limitations</b><ul>{finding.limitations.map((x, i) => <li key={i}>{x}</li>)}</ul></>}{finding.alternative_explanations.length > 0 && <><b>Alternative explanations</b><ul>{finding.alternative_explanations.map((x, i) => <li key={i}>{x}</li>)}</ul></>}{finding.recommended_action && <div className="recommended"><b>Recommended action</b><p>{finding.recommended_action}</p></div>}</div>}</div>;
}
function CorrelationDisplay({ data }: { data: CorrelationResponse }) {
  const r = data.result;
  const tone = r.outcome === 'temporally_consistent' ? 'green' : r.outcome === 'contradiction_candidate' ? 'amber' : 'grey';
  const [showRaw, setShowRaw] = useState(false);
  return <div className="correlation-output"><div className={`outcome-banner ${tone}`}><div className="outcome-icon">{tone === 'green' ? <CheckCircle2 size={23}/> : tone === 'amber' ? <AlertTriangle size={23}/> : <Activity size={23}/>}</div><div><span>RESULT</span><h3>{outcomeLabel[r.outcome]}</h3><p>{r.outcome === 'temporally_consistent' ? 'The measured observations agree within the stated tolerance; this does not establish authenticity.' : r.outcome === 'contradiction_candidate' ? 'The measured observations disagree beyond the stated tolerance. This is a candidate for investigation, not a tampering verdict.' : 'No reliable comparison was made because the link or clock relationship is not established.'}</p></div></div>
    <div className="result-meta"><div><span>Correlation ID</span><b>{r.correlation_id}</b></div><div><span>Result digest</span><b className="mono">{shortHash(data.digest)}</b></div><div><span>Audit references</span><b>{r.audit_references.length}</b></div></div>
    <div className="result-section"><h4><Activity size={16}/> Why this result?</h4><ul>{r.reasons.map((x, i) => <li key={i}>{x}</li>)}</ul>{r.clock_assumptions.length > 0 && <div className="assumptions"><b>Clock assumptions</b><ul>{r.clock_assumptions.map((x, i) => <li key={i}>{x}</li>)}</ul></div>}</div>
    {r.alternative_explanations.length > 0 && <div className="result-section"><h4><AlertTriangle size={16}/> Alternative explanations</h4><ul>{r.alternative_explanations.map((x, i) => <li key={i}>{x}</li>)}</ul></div>}
    {r.limitations.length > 0 && <div className="result-section"><h4><ShieldAlert size={16}/> Limitations</h4><ul>{r.limitations.map((x, i) => <li key={i}>{x}</li>)}</ul></div>}
    <div className="result-section"><h4><Link2 size={16}/> Audit references</h4>{r.audit_references.length ? r.audit_references.map((a, i) => <div className="audit-ref" key={i}><BadgeCheck size={15}/><span>Sequence {String(a.sequence ?? '—')} · {String(a.event_type ?? 'audit event')}</span><code>{String(a.event_hash ?? '')}</code></div>) : <p className="muted">No audit reference was returned.</p>}</div>
    <button className="button button-secondary raw-toggle" onClick={() => setShowRaw(x => !x)}>{showRaw ? 'Hide' : 'Show'} measured observations and raw result <ChevronDown size={15} className={showRaw ? 'rotate' : ''}/></button>{showRaw && <pre className="raw-json">{JSON.stringify({ subject: r.subject, reference: r.reference, computed: r.computed, graph: data.graph, finding: data.finding }, null, 2)}</pre>}
    <div className="verdict-policy"><ShieldCheck size={15}/>{r.verdict_policy}</div>
  </div>;
}
