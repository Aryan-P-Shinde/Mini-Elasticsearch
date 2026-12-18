// Same idea for a server started with NO MINI_ES_DOC_VALUES, on port 9232: python -m uvicorn server:app --port 9232
const {JSDOM}=require("jsdom");const BASE="http://127.0.0.1:9232";const sleep=ms=>new Promise(r=>setTimeout(r,ms));let f=0;const ok=(c,m)=>{console.log((c?"PASS ":"FAIL ")+m);if(!c)f++};
(async()=>{const dom=await JSDOM.fromURL(BASE+"/ui",{runScripts:"dangerously",resources:"usable",pretendToBeVisual:true,beforeParse(w){w.fetch=(u,o)=>fetch(new URL(u,BASE),o)}});
const w=dom.window,d=w.document,$=s=>d.querySelector(s);const until=async(g,ms=4000)=>{const t=Date.now();while(Date.now()-t<ms){try{if(g())return true}catch(e){}await sleep(40)}return false};
ok(await until(()=>/empty/.test($("#out").textContent)&&!/failed/i.test($("#out").textContent)),"bare server, empty index: empty state, no error");
ok(/No filterable fields/.test($("#filters").textContent),"hint explains how to enable filters");
$("#out .msg button").click();ok(await until(()=>/12 documents are indexed/.test($("#out").textContent)),"after loading samples an empty query prompts for a search");
$("#q").value="index";$("#q").dispatchEvent(new w.Event("input"));ok(await until(()=>d.querySelectorAll(".hit").length>=1),"text search works without any schema");
console.log(f?"FAILED":"BARE-SERVER CHECKS PASSED");process.exit(f?1:0)})();
