// Browser-less end-to-end check of the /ui page (jsdom runs the real page script against a live server).
// Needs Node 18+ and `npm install jsdom` in this folder. Start the server first:
//   MINI_ES_DOC_VALUES="price=float,brand=keyword,created=date" python -m uvicorn server:app --port 9231
//   node e2e.js          (jsdom has no layout engine: it cannot check how the page LOOKS)
const {JSDOM}=require("jsdom");const BASE="http://127.0.0.1:9231";
const sleep=ms=>new Promise(r=>setTimeout(r,ms));let fails=0;
const ok=(c,m)=>{console.log((c?"PASS ":"FAIL ")+m);if(!c)fails++};
(async()=>{
const dom=await JSDOM.fromURL(BASE+"/ui",{runScripts:"dangerously",resources:"usable",pretendToBeVisual:true,beforeParse(w){
 w.fetch=(u,o)=>fetch(new URL(u,BASE),o);w.confirm=()=>true;
 w.HTMLDialogElement.prototype.showModal=function(){this.setAttribute("open","")};w.HTMLDialogElement.prototype.close=function(){this.removeAttribute("open")}}});
const w=dom.window,d=w.document,$=s=>d.querySelector(s);
const until=async(f,ms=4000)=>{const t=Date.now();while(Date.now()-t<ms){try{if(f())return true}catch(e){}await sleep(40)}return false};
ok(await until(()=>$("#count").textContent==="0 documents"),"header shows 0 documents");
ok(await until(()=>$("#out .msg h2")&&$("#out .msg h2").textContent==="This index is empty"),"empty state offered");
ok($("[data-f=brand]")&&$("[data-f=price]")&&$("[data-f=created]"),"filters built from the server schema (keyword, number, date)");
ok([...$("#sort").options].map(o=>o.value).includes("price:desc"),"sort options built from schema");
$("#out .msg button").click();
ok(await until(()=>d.querySelectorAll(".hit").length===12),"load samples -> 12 results");
ok($("#count").textContent==="12 documents","count updated");
ok(d.querySelectorAll("[data-f=brand] li").length===3,"brand facet has 3 values");
ok(d.querySelectorAll(".bars li").length>=5,"date histogram bars rendered");
// search + highlight
$("#q").value="fuzzy automata";$("#q").dispatchEvent(new w.Event("input"));
ok(await until(()=>$(".hit h3")&&/Fuzzy matching/.test($(".hit h3").textContent)&&$(".hit mark")),"query ranks the fuzzy article first and highlights terms");
ok(/for .fuzzy automata./.test($("#status").textContent),"status shows total and query");
// AND vs OR
d.querySelector("[name=op][value=and]").click();await until(()=>d.querySelectorAll(".hit").length===1);
ok(d.querySelectorAll(".hit").length===1,"All words narrows to the one article containing both");
d.querySelector("[name=op][value=or]").click();
// facet filter
$("#q").value="";$("#q").dispatchEvent(new w.Event("input"));await until(()=>d.querySelectorAll(".hit").length===12);
[...d.querySelectorAll("[data-f=brand] button")].find(b=>b.textContent.startsWith("bolt")).click();
ok(await until(()=>d.querySelectorAll(".hit").length===4),"clicking facet 'bolt' filters to 4");
ok($("[data-f=brand] button[aria-pressed=true]")!==null,"active facet marked aria-pressed");
// numeric range
$("#price-a").value="20";$("#price-a").dispatchEvent(new w.Event("change"));
ok(await until(()=>d.querySelectorAll(".hit").length===3),"price min 20 with bolt -> 3 (20, 22, 35)");
// sort
$("#sort").value="price:desc";$("#sort").dispatchEvent(new w.Event("change"));
ok(await until(()=>/Leader election/.test($(".hit h3").textContent)),"sort price high to low puts the 35 item first");
// date bar click
$("#price-a").value="";$("#price-a").dispatchEvent(new w.Event("change"));
[...d.querySelectorAll("[data-f=brand] button[aria-pressed=true]")].forEach(b=>b.click());await until(()=>d.querySelectorAll(".hit").length===12);
d.querySelectorAll(".bars li button")[0].click();
ok(await until(()=>d.querySelectorAll(".hit").length===2&&$("#created-a").value==="2025-01-01"&&$("#created-b").value==="2025-01-31"),"clicking a month bar filters that month");
// add document through the dialog
$("#add").click();ok($("#dlg").hasAttribute("open")&&$("#f-price")&&$("#f-created"),"add dialog opens with schema fields");
$("#form").dispatchEvent(new w.Event("submit",{cancelable:true}));ok($("#ferr").textContent==="An id is required.","empty id shows an error");
$("#f-id").value="mine";$("#f-title").value="Zebra crossing";$("#f-price").value="5";$("#f-created").value="2025-01-20";
$("#form").dispatchEvent(new w.Event("submit",{cancelable:true}));
ok(await until(()=>$("#count").textContent==="13 documents"&&!$("#dlg").hasAttribute("open")),"saving adds the document and closes the dialog");
// delete
$("#created-a").value="";$("#created-b").value="";$("#created-a").dispatchEvent(new w.Event("change"));
$("#q").value="zebra";$("#q").dispatchEvent(new w.Event("input"));await until(()=>/Zebra/.test(($(".hit h3")||{}).textContent||""));
[...d.querySelectorAll(".hit .del")][0].click();
ok(await until(()=>$("#count").textContent==="12 documents"),"delete removes it");
// error state: invalid price type goes to server as filter on keyword? use bad query
$("#q").value='"unterminated';$("#q").dispatchEvent(new w.Event("input"));
await sleep(900);ok(d.querySelectorAll(".hit").length>0||$("#out .msg"),"an odd query shows results or a message, never a blank page");
// server unreachable
w.fetch=()=>Promise.reject(new Error("net"));$("#q").value="x";$("#q").dispatchEvent(new w.Event("input"));
ok(await until(()=>/Cannot reach the server/.test($("#out").textContent)&&$("#out .msg button")),"unreachable server shows a message with Retry");
// XSS safety
w.fetch=(u,o)=>fetch(new URL(u,BASE),o);
await fetch(BASE+"/docs/x1",{method:"PUT",headers:{"content-type":"application/json"},body:JSON.stringify({title:"<img src=x onerror=window.__x=1> payload",body:"<script>window.__x=1<\/script>"})});
$("#q").value="payload";$("#q").dispatchEvent(new w.Event("input"));
ok(await until(()=>/payload/.test(($(".hit h3")||{}).textContent||"")),"hostile document is shown");
ok(!w.__x&&d.querySelectorAll(".hit img,.hit script").length===0,"document HTML is rendered as text, not executed");
console.log(fails?`${fails} FAILED`:"ALL UI CHECKS PASSED");process.exit(fails?1:0)})().catch(e=>{console.error(e);process.exit(2)});
