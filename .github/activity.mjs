import {writeFileSync} from 'node:fs'
const query = `query($cursor:String){ user(login:"prajwal-purohit"){
  contributionsCollection { contributionCalendar { totalContributions weeks { contributionDays { weekday contributionCount } } } }
  pullRequests { totalCount } starredRepositories { totalCount }
  repositories(first:100, after:$cursor, privacy:PUBLIC, ownerAffiliations:[OWNER]){
    nodes { forkCount stargazerCount }
    pageInfo { hasNextPage endCursor }
  }
}}`
let cursor=null, user, forks=0, stars=0
do {
  const res=await fetch("https://api.github.com/graphql",{method:"POST",headers:{
    Authorization:"Bearer "+process.env.GH_TOKEN,"Content-Type":"application/json"
  },body:JSON.stringify({query,variables:{cursor}})})
  const data=await res.json()
  if(!res.ok || data.errors) throw Error(JSON.stringify(data.errors || res.status))
  user=data.data.user
  const {nodes,pageInfo}=user.repositories
  for(const repo of nodes){ forks+=repo.forkCount; stars+=repo.stargazerCount }
  cursor=pageInfo.hasNextPage?pageInfo.endCursor:null
} while(cursor)
const {weeks,totalContributions}=user.contributionsCollection.contributionCalendar
const stats=[['Contributions · 1y',totalContributions],['Pull requests',user.pullRequests.totalCount],['Forks received',forks],['Stars received',stars],['Repos starred',user.starredRepositories.totalCount]]
let svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 208" font-family="system-ui,sans-serif"><title>'+stats.map(s=>s.join(' ')).join(', ')+'</title><style>svg{fill:#20252a}.day{fill:#9ea6ae;opacity:.19}.active{fill:#20252a}@media(prefers-color-scheme:dark){svg,.active{fill:#eff4fa}}@media(prefers-reduced-motion:no-preference){g{animation:wave 8s ease-in-out infinite}@keyframes wave{0%,18%,100%{opacity:1}9%{opacity:.58}}}</style>'
stats.forEach(([label,n],i)=>{
  const x=82+i*164
  svg+='<text text-anchor="middle" x="'+x+'" y="34" font-size="28" font-weight="600">'+n+'</text><text text-anchor="middle" x="'+x+'" y="58" font-size="14">'+label+'</text>'
})
weeks.forEach(({contributionDays},i)=>{
  svg+='<g style="animation-delay:'+i*.05+'s">'
  for(const {weekday,contributionCount:n} of contributionDays){
    svg+='<circle class="'+(n?'active':'day')+'" cx="'+(20+i*780/(weeks.length-1)).toFixed(2)+'" cy="'+(89+weekday*16)+'" r="'+(n?Math.min(7,3+Math.sqrt(n)):2)+'"/>'
  }
  svg+='</g>'
})
writeFileSync('assets/activity.svg',svg+'</svg>\n')
