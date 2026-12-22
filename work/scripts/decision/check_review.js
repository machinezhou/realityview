// Test the standalone viewer's path mapping and controls without requesting a server.
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const assert = require("node:assert/strict");
const base = path.resolve(__dirname,"../../../runs/phase4_5d");
const html = fs.readFileSync(path.join(base,"index.html"),"utf8");
const elements = new Map();
for(const [,id] of html.matchAll(/ id="([^"]+)"/g)){
    elements.set(id,{options:[],add(item){this.options.push(item.value)}});
}
const get = id => elements.get(id);
get("route").value="straight";
get("t").value=41;
const scope = vm.createContext({document:{getElementById:get},Option:class{constructor(text,value){this.value=value}}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],scope);
assert.equal(get("a").src,"straight/score/patch_guard/041.png");
assert.equal(get("b").src,"../phase4_5d_symmetric/straight/score/history/041.png");
let count=0;
for(const route of ["straight","turn"]){
    get("route").value=route;
    for(const arm of get("right").options){
        get("right").value=arm;
        for(let i=0;i<=100;i++){
            get("t").value=i;
            get("t").oninput();
            for(const field of ["a","b","movie"]){
                const file=get(field)[field==="movie"?"href":"src"];
                assert.ok(fs.statSync(path.resolve(base,file)).size>0,file);
            }
            assert.equal(get("data").textContent.includes("空间通过"),arm!=="truth");
            count++;
        }
    }
}
get("next").onclick();
assert.equal(get("t").value,0);
get("prev").onclick();
assert.equal(get("t").value,100);
get("flip").onclick();
assert.equal(get("left").value,"truth");
assert.equal(count,3030);
console.log("PASS",count,"frames including both references");
