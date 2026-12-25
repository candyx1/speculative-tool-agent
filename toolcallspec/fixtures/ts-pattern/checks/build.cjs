const ts=require('/opt/toolcallspec-node/node_modules/typescript');
const esbuild=require('/opt/toolcallspec-node/node_modules/esbuild');
const prog=ts.createProgram(['adapter.ts','checks/globals.d.ts'],{noEmit:true,strict:true,skipLibCheck:true,target:ts.ScriptTarget.ES2022,module:ts.ModuleKind.CommonJS});
const errors=ts.getPreEmitDiagnostics(prog).filter(d=>d.category===ts.DiagnosticCategory.Error);
if(errors.length){console.error(ts.formatDiagnosticsWithColorAndContext(errors,{getCurrentDirectory:()=>process.cwd(),getCanonicalFileName:x=>x,getNewLine:()=>"\n"}));process.exit(1);}
esbuild.buildSync({entryPoints:['adapter.ts'],bundle:true,platform:'node',format:'cjs',outfile:'artifacts/adapter.cjs'});
console.log('TYPECHECK_AND_BUILD_OK');
