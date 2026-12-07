"""Populate the retained strict-OOXML ICIICE template without rewriting its styles."""
from pathlib import Path
from copy import deepcopy
from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree as E
from PIL import Image
import re, json, hashlib

BASE = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MAN = BASE / 'manuscript'
OUT = BASE / 'submission'
TEMPLATE = Path('/Users/nikita/Downloads/ICIICE__шаблон.docx')
W = 'http://purl.oclc.org/ooxml/wordprocessingml/main'
R = 'http://purl.oclc.org/ooxml/officeDocument/relationships'
A = 'http://purl.oclc.org/ooxml/drawingml/main'
WP = 'http://purl.oclc.org/ooxml/drawingml/wordprocessingDrawing'
PIC = 'http://purl.oclc.org/ooxml/drawingml/picture'
PR = 'http://schemas.openxmlformats.org/package/2006/relationships'
NS = {'w': W}
z = ZipFile(TEMPLATE)
original = {n: z.read(n) for n in z.namelist()}
root0 = E.fromstring(original['word/document.xml'])
body0 = root0.find('w:body', NS)
styles0 = E.fromstring(original['word/styles.xml'])

def el(tag, **attrs):
    x = E.Element(f'{{{W}}}{tag}')
    for k, v in attrs.items(): x.set(f'{{{W}}}{k}', str(v))
    return x

def prop(parent, tag, **attrs):
    x = parent.find(f'{{{W}}}{tag}')
    if x is None: x = el(tag); parent.append(x)
    for k, v in attrs.items(): x.set(f'{{{W}}}{k}', str(v))
    return x

def order_properties(root):
    # Word is less tolerant of out-of-order strict OOXML than the preview renderer.
    orders={
        'pPr':'pStyle keepNext keepLines pageBreakBefore framePr widowControl numPr suppressLineNumbers pBdr shd tabs suppressAutoHyphens kinsoku wordWrap overflowPunct topLinePunct autoSpaceDE autoSpaceDN bidi adjustRightInd snapToGrid spacing ind contextualSpacing mirrorIndents suppressOverlap jc textDirection textAlignment textboxTightWrap outlineLvl divId cnfStyle rPr sectPr pPrChange',
        'rPr':'rStyle rFonts b bCs i iCs caps smallCaps strike dstrike outline shadow emboss imprint noProof snapToGrid vanish webHidden color spacing w kern position sz szCs highlight u effect bdr shd fitText vertAlign rtl cs em lang eastAsianLayout specVanish oMath rPrChange',
        'sectPr':'headerReference footerReference footnotePr endnotePr type pgSz pgMar paperSrc pgBorders lnNumType pgNumType cols formProt vAlign noEndnote titlePg textDirection bidi rtlGutter docGrid printerSettings sectPrChange',
        'tblPr':'tblStyle tblpPr tblOverlap bidiVisual tblStyleRowBandSize tblStyleColBandSize tblW jc tblCellSpacing tblInd tblBorders shd tblLayout tblCellMar tblLook tblCaption tblDescription tblPrChange',
        'trPr':'cnfStyle divId gridBefore gridAfter wBefore wAfter cantSplit trHeight tblHeader tblCellSpacing jc hidden ins del trPrChange',
        'tcPr':'cnfStyle tcW gridSpan hMerge vMerge tcBorders shd noWrap tcMar textDirection tcFitText vAlign hideMark headers cellIns cellDel cellMerge tcPrChange',
    }
    for node in root.iter():
        if E.QName(node).namespace != W:continue
        order=orders.get(E.QName(node).localname)
        if order:
            ranks={v:i for i,v in enumerate(order.split())}
            node[:]=sorted(node,key=lambda c:ranks.get(E.QName(c).localname,999))

def pp(p):
    v = p.find('w:pPr', NS)
    if v is None: v = el('pPr'); p.insert(0, v)
    return v

def run(p, text, italic=None, bold=None, size=None, sub=None):
    # Native Word sub/superscript avoids font substitution for specialist codepoints.
    if re.search('[ᵢⱼᵃᵇ]',text):
        last=None
        for part in re.split('([ᵢⱼᵃᵇ]+)',text):
            if not part:continue
            if part[0] in 'ᵢⱼᵃᵇ':
                last=run(p,part.translate(str.maketrans('ᵢⱼᵃᵇ','ijab')),italic,bold,size,'subscript' if part[0] in 'ᵢⱼ' else 'superscript')
            else:last=run(p,part,italic,bold,size,sub)
        return last
    r = el('r'); p.append(r)
    if any(v is not None for v in [italic,bold,size,sub]):
        rp = el('rPr'); r.append(rp)
        if italic is not None: prop(rp, 'i', val=int(italic))
        if bold is not None: prop(rp, 'b', val=int(bold))
        if size is not None: prop(rp,'sz',val=int(2*size))
        if sub is not None: prop(rp,'vertAlign',val=sub)
    for j, part in enumerate(text.split('\n')):
        if j: r.append(el('br'))
        if part == '\t': r.append(el('tab')); continue
        t = el('t'); t.text = part; t.set('{http://www.w3.org/XML/1998/namespace}space','preserve'); r.append(t)
    return r

def para(style, text='', **kwargs):
    # Copy actual source paragraph properties, stripping only sample-specific content.
    sample = next((p for p in body0 if p.tag == f'{{{W}}}p' and p.find('w:pPr/w:pStyle', NS) is not None and p.find('w:pPr/w:pStyle', NS).get(f'{{{W}}}val') == style), None)
    p = el('p')
    if sample is not None and sample.find('w:pPr', NS) is not None:
        p.append(deepcopy(sample.find('w:pPr', NS)))
        for v in list(pp(p)):
            if E.QName(v).localname in ['sectPr', 'rPr']: pp(p).remove(v)
    else: prop(pp(p),'pStyle',val=style)
    if style in ['Heading1','Heading2','Heading5']:prop(pp(p),'keepNext')
    if style=='references':prop(pp(p),'keepLines')
    if text: run(p,text,**kwargs)
    return p

def plain(s):
    s = re.sub(r'(?m)^\s*%.*$', '', s)
    s = re.sub(r'\\cite(?:\[([^]]*)\])?\{([^}]+)\}', lambda m: '['+', '.join(str(CITE[k]) for k in m[2].split(',')) + (', '+plain(m[1]) if m[1] else '')+']',s)
    s = re.sub(r'\\ref\{([^}]+)\}',lambda m:{'fig:architecture':'1','fig:results':'2','tab:main':'I'}[m[1]],s)
    s = s.replace(r'\Delta','Δ').replace(r'\quad',' ').replace(r'\,','').replace(r'\%','%').replace(r'\&','&').replace(r'\_','_')
    s = s.replace(r'\texttt{','{').replace(r'\emph{','{').replace(r'\textit{','{').replace(r'\url{','{')
    s = s.replace(r'\BIBentryALTinterwordspacing','').replace(r'\BIBentrySTDinterwordspacing','')
    s = s.replace(r'\newblock',' ').replace(r'\relax','')
    s = s.replace(r'{\"o}', 'ö').replace(r'\"o','ö')
    s = re.sub(r'\$\^\{([^}]+)\}\$',lambda m:m[1].translate(str.maketrans('ab','ᵃᵇ')),s)
    math={'i':'i','j':'j','w_{ij}':'wᵢⱼ','z_{ij}':'zᵢⱼ','s_i':'sᵢ','[0,1]':'[0, 1]','n=10':'n = 10'}
    s = re.sub(r'\$([^$]+)\$',lambda m:math.get(m[1],m[1].replace('-', '−')),s)
    s = s.replace('~',' ').replace('---','—').replace('--','–').replace('``','“').replace("''",'”')
    s = s.replace('{','').replace('}','')
    return re.sub(r'\s+',' ',s).strip()

BBL = (MAN/'paper.bbl').read_text()
refs = re.findall(r'\\bibitem\{([^}]+)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})', BBL, re.S)
CITE = {k:i+1 for i,(k,_) in enumerate(refs)}
assert len(refs) == 18

def append_inline(p, text):
    # Preserve source URL destinations as real hyperlinks, and italics for variables.
    for part in re.split(r'(https?://[^\s}]+)', text):
        if part.startswith(('https://','http://')):
            rid = 'rIdSubmissionLink'+str(len(links)+1)
            links.append((rid,part))
            h=E.SubElement(p, f'{{{W}}}hyperlink', {f'{{{R}}}id':rid})
            run(h,part)
        else:
            run(p,part)

def textpara(text, style='BodyText'):
    p=para(style);append_inline(p,plain(text));return p

def section(columns=2, header=False, kind='continuous'):
    # Exact geometry copied from the actual source section pattern.
    src = root0.xpath('//w:sectPr[w:cols[@w:num="2"]]',namespaces=NS)[0] if columns==2 else root0.xpath('//w:sectPr',namespaces=NS)[0]
    s=deepcopy(src)
    for v in list(s):
        if E.QName(v).localname in ['headerReference','footerReference','titlePg','type']: s.remove(v)
    if header:
        h=el('headerReference',type='first');h.set(f'{{{R}}}id','rId8');s.insert(0,h)
        s.append(el('titlePg'))
    prop(s,'type',val=kind)
    cols=prop(s,'cols',space='18pt' if columns==2 else '36pt')
    if columns>1: cols.set(f'{{{W}}}num',str(columns))
    elif f'{{{W}}}num' in cols.attrib:del cols.attrib[f'{{{W}}}num']
    return s

def close_section(body, columns, header=False, kind='continuous'):
    p=el('p');ppr=pp(p)
    prop(ppr,'spacing',before='0pt',after='0pt',line='1pt',lineRule='exact')
    prop(ppr,'rPr');prop(ppr.find('w:rPr',NS),'sz',val='2')
    ppr.append(section(columns,header,kind));body.append(p)

def image_para(name,width_pt,alt):
    file=MAN/'figures/export'/name
    with Image.open(file) as im: w,h=im.size
    cx=int(width_pt*12700);cy=int(cx*h/w)
    rid='rIdSubmissionImage'+str(len(images)+1)
    images.append((rid,file))
    p=para('Normal');prop(pp(p),'keepNext');prop(pp(p),'spacing',before='0pt',after='0pt')
    r=el('r');p.append(r);d=el('drawing');r.append(d)
    inline=E.SubElement(d,f'{{{WP}}}inline',distT='0',distB='0',distL='0',distR='0')
    E.SubElement(inline,f'{{{WP}}}extent',cx=str(cx),cy=str(cy))
    E.SubElement(inline,f'{{{WP}}}docPr',id=str(len(images)),name='Figure '+str(len(images)),descr=alt)
    frame=E.SubElement(inline,f'{{{WP}}}cNvGraphicFramePr')
    E.SubElement(frame,f'{{{A}}}graphicFrameLocks',noChangeAspect='1')
    graphic=E.SubElement(inline,f'{{{A}}}graphic');data=E.SubElement(graphic,f'{{{A}}}graphicData',uri=PIC)
    pic=E.SubElement(data,f'{{{PIC}}}pic')
    nv=E.SubElement(pic,f'{{{PIC}}}nvPicPr');E.SubElement(nv,f'{{{PIC}}}cNvPr',id='0',name=file.name);E.SubElement(nv,f'{{{PIC}}}cNvPicPr')
    fill=E.SubElement(pic,f'{{{PIC}}}blipFill');E.SubElement(fill,f'{{{A}}}blip',{f'{{{R}}}embed':rid})
    stretch=E.SubElement(fill,f'{{{A}}}stretch');E.SubElement(stretch,f'{{{A}}}fillRect')
    sp=E.SubElement(pic,f'{{{PIC}}}spPr');xf=E.SubElement(sp,f'{{{A}}}xfrm');E.SubElement(xf,f'{{{A}}}off',x='0',y='0');E.SubElement(xf,f'{{{A}}}ext',cx=str(cx),cy=str(cy))
    geom=E.SubElement(sp,f'{{{A}}}prstGeom',prst='rect');E.SubElement(geom,f'{{{A}}}avLst')
    return p

def table(block,ru):
    raw=re.search(r'\\begin\{tabular\*\}.*?\n(.*?)\\end\{tabular\*\}',block,re.S)[1]
    raw=re.sub(r'\\(?:toprule|midrule|bottomrule)','',raw)
    raw=re.sub(r'\\addlinespace\[[^]]*\]','',raw)
    rows=[[plain(c) for c in row.split('&')] for row in raw.split(r'\\') if row.strip()]
    assert len(rows)==6 and all(len(v)==5 for v in rows),rows
    t=deepcopy(body0[76]);
    for x in list(t):
        if E.QName(x).localname=='tr':t.remove(x)
    pr=t.find('w:tblPr',NS)
    if pr is None:pr=el('tblPr');t.insert(0,pr)
    prop(pr,'tblW',w='5033',type='dxa');prop(pr,'tblLayout',type='fixed')
    margins=prop(pr,'tblCellMar')
    for side in ['top','bottom']:prop(margins,side,w='30',type='dxa')
    for side in ['left','right']:prop(margins,side,w='32',type='dxa')
    widths=[1300,680,680,1540,833]
    grid=t.find('w:tblGrid',NS)
    if grid is None:grid=el('tblGrid');t.insert(1,grid)
    for x in list(grid):grid.remove(x)
    for w in widths:prop_dummy=el('gridCol',w=w);grid.append(prop_dummy)
    for i,row in enumerate(rows):
        tr=el('tr');t.append(tr);trpr=el('trPr');tr.append(trpr);prop(trpr,'cantSplit')
        if i==0:prop(trpr,'tblHeader')
        for j,(txt,w) in enumerate(zip(row,widths)):
            tc=el('tc');tr.append(tc);tcpr=el('tcPr');tc.append(tcpr);prop(tcpr,'tcW',w=w,type='dxa');prop(tcpr,'vAlign',val='center')
            p=para('tablecolhead' if i==0 else 'tablecopy');prop(pp(p),'spacing',before='0pt',after='0pt');prop(pp(p),'jc',val='start' if j==0 else 'center')
            run(p,txt);tc.append(p)
    note=block.split(r'\scriptsize\raggedright',1)[1].split(r'\end{table}',1)[0].rstrip().removesuffix('}')
    note=note.replace(r'95\% percentile bootstrap interval',r'95\% percentile bootstrap confidence interval (CI)')
    caption=plain(re.search(r'\\caption\{(.*?)\}\s*\\label',block,re.S)[1])
    cap=para('tablehead',caption);prop(pp(cap),'keepNext')
    return cap,t,textpara(note,'figurecaption')

def parse_blocks(tex):
    body=tex.split(r'\end{IEEEkeywords}',1)[1].split(r'\bibliographystyle',1)[0]
    body=body.split(r'\begin{english}',1)[0]
    # Keep diagram 1 aside until the first architecture citation, so figures follow citations.
    arch=re.search(r'\\begin\{figure\*\}.*?\\end\{figure\*\}',body,re.S)[0]
    body=body.replace(arch,'')
    pattern=r'(\\begin\{(?:figure|table|equation)\}.*?\\end\{(?:figure|table|equation)\}|\\(?:section\*?|subsection)\{[^}]+\})'
    parts=re.split(pattern,body,flags=re.S)
    blocks=[]
    for part in parts:
        if not part.strip():continue
        if part.startswith('\\begin') or re.match(r'\\(?:section|subsection)',part):blocks.append(part.strip())
        else:blocks.extend(s.strip() for s in part.strip().split('\n\n') if s.strip())
    return arch,blocks

def caption(block):
    return plain(re.search(r'\\caption\{(.*?)\}\s*\\label',block,re.S)[1])

def build(lang):
    global images,links
    images=[];links=[]
    ru=lang=='RU';blind=lang=='Blind'
    tex=(MAN/('paper_ru.tex' if ru else 'paper.tex')).read_text()
    (HERE/'work'/('paper_ru.tex' if ru else 'paper.tex')).write_text(tex)
    root=deepcopy(root0);body=root.find('w:body',NS)
    for x in list(body):body.remove(x)
    title=re.search(r'\\title\{([^}]+)\}',tex)[1]
    body.append(para('papertitle',title))
    close_section(body,1,header=True)
    authors=[('Nikita Tishin','МГТУ им. Н. Э. Баумана' if ru else 'Bauman Moscow State\nTechnical University','Москва, Россия' if ru else 'Moscow, Russia','itishinn@gmail.com'),('Anastasia Chuprina','ООО «АИ ЛАБ»' if ru else 'AI LAB LLC','',''),('Leonid Gelvikh','ООО «АИ ЛАБ»' if ru else 'AI LAB LLC','',''),('Alexandra Axenova','ООО «АИ ЛАБ»' if ru else 'AI LAB LLC','','')]
    if blind:
        body.append(para('Author','Anonymous authors',size=9))
        close_section(body,1)
    else:
        p=para('Author')
        prop(pp(p),'spacing',before='5pt',after='2pt')
        for i,(name,org,city,email) in enumerate(authors):
            if i:
                br=el('r');br.append(el('br',type='column'));p.append(br)
            run(p,name,italic=False,size=9);run(p,'\n'+org,italic=True,size=9)
            if city:run(p,'\n'+city,size=9)
            if email:run(p,'\n'+email,size=9)
        body.append(p)
        authorsec=section(1);prop(authorsec,'cols',num='4',space='10.80pt')
        p=el('p');pp(p).append(authorsec);prop(pp(p),'spacing',before='0pt',after='0pt',line='1pt',lineRule='exact');body.append(p)
    abstract=plain(re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}',tex,re.S)[1])
    abstract=abstract.replace('%-м','-процентном').replace('%',' процента' if ru else ' percent').replace('–',' до ' if ru else ' to ')
    abstract=abstract.replace('An LLM judge','A large language model judge')
    p=para('Abstract');run(p,'Аннотация—' if ru else 'Abstract—',italic=True);run(p,abstract);body.append(p)
    kw=plain(re.search(r'\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}',tex,re.S)[1])
    body.append(para('Keywords',('Ключевые слова—' if ru else 'Keywords—')+kw))
    arch,blocks=parse_blocks(tex);arch_inserted=False
    for block in blocks:
        if block.startswith(r'\section') or block.startswith(r'\subsection'):
            cmd,head=re.match(r'\\(section\*?|subsection)\{([^}]+)\}',block).groups()
            body.append(para({'section':'Heading1','section*':'Heading5','subsection':'Heading2'}[cmd],head))
        elif block.startswith(r'\begin{equation}'):
            p=para('equation');prop(pp(p),'jc',val='start')
            run(p,'\t');run(p,'sᵢ = (∑ⱼ wᵢⱼ zᵢⱼ) / (∑ⱼ∈Pᵢ wᵢⱼ).',italic=True)
            run(p,'\t');run(p,'(1)');body.append(p)
            for r in p.findall('w:r',NS):
                rp=r.find('w:rPr',NS)
                if rp is None:rp=el('rPr');r.insert(0,rp)
                prop(rp,'rFonts',ascii='Times New Roman',hAnsi='Times New Roman',cs='Times New Roman')
            explanation='Здесь Pᵢ — множество критериев с положительным весом для истории i.' if ru else 'Here, Pᵢ is the set of criteria with positive weights for conversation i.'
            body.append(textpara(explanation))
        elif block.startswith(r'\begin{figure}'):
            body.append(image_para('fig2_results_'+('ru' if ru else 'en')+'.png',251.65,'Paired differences and components of the HealthBench weighted score'))
            body.append(para('figurecaption',caption(block)))
        elif block.startswith(r'\begin{table}'):
            cap,t,note=table(block,ru);body.append(cap);body.append(t)
            # Table note is unnumbered, using its native source role.
            prop(pp(note),'numPr');prop(pp(note).find('w:numPr',NS),'numId',val='0')
            body.append(note)
        else:
            block=block.replace('EMO Core takes these decisions','The FemFedora emotional core (EMO Core) takes these decisions')
            block=block.replace('В EMO Core эти решения','В эмоциональном ядре FemFedora (EMO Core) эти решения')
            if '(EMO Core)' in block:
                block=block.rstrip().removesuffix('.') + (' (рис.~\\ref{fig:architecture}).' if ru else ' (Fig.~\\ref{fig:architecture}).')
            block=block.replace('work on LLM judges','work on language model judges').replace('исследования LLM-оценщиков','исследования оценщиков на основе языковых моделей')
            p=textpara(block);body.append(p)
            if block.startswith(('The closest architecture','Ближе всего')) and not arch_inserted:
                close_section(body,2)
                picture=image_para('fig1_architecture_'+('ru' if ru else 'en')+'.png',522.7,'EMO Core pipeline and model-only baseline with user state and emergency bypass')
                prop(pp(picture),'pageBreakBefore')
                body.append(picture)
                body.append(para('figurecaption',caption(arch)))
                close_section(body,1)
                arch_inserted=True
    assert arch_inserted
    body.append(para('Heading5','Литература' if ru else 'References'))
    for key,ref in refs:
        p=para('references');append_inline(p,plain(ref));body.append(p)
    # The template ends the two-column body with a continuous one-column section.
    # This balances the final bibliography columns without changing page geometry.
    close_section(body,2)
    body.append(section(1))
    order_properties(root)
    # End notes contain no source references and are retained unchanged, as are all styles.
    data=original.copy();data['word/document.xml']=E.tostring(root,xml_declaration=True,encoding='UTF-8',standalone=True)
    footer=E.fromstring(data['word/footer1.xml'])
    for x in list(footer):footer.remove(x)
    footer.append(el('p'));data['word/footer1.xml']=E.tostring(footer,xml_declaration=True,encoding='UTF-8',standalone=True)
    rels=E.fromstring(data['word/_rels/document.xml.rels'])
    for rid,f in images:
        E.SubElement(rels,f'{{{PR}}}Relationship',Id=rid,Type=R+'/image',Target='media/'+f.name)
        data['word/media/'+f.name]=f.read_bytes()
    for rid,url in links:E.SubElement(rels,f'{{{PR}}}Relationship',Id=rid,Type=R+'/hyperlink',Target=url,TargetMode='External')
    data['word/_rels/document.xml.rels']=E.tostring(rels,xml_declaration=True,encoding='UTF-8',standalone=True)
    ct=E.fromstring(data['[Content_Types].xml']);ctns=E.QName(ct).namespace
    if not any(v.get('Extension')=='png' for v in ct):E.SubElement(ct,f'{{{ctns}}}Default',Extension='png',ContentType='image/png')
    data['[Content_Types].xml']=E.tostring(ct,xml_declaration=True,encoding='UTF-8',standalone=True)
    core=E.fromstring(data['docProps/core.xml']);dc='http://purl.org/dc/elements/1.1/';cp=E.QName(core).namespace
    for x in core:
        local=E.QName(x).localname
        if local in ['creator','lastModifiedBy','subject','keywords','description']:x.text=''
        elif local=='title':x.text=title
        elif local=='revision':x.text='1'
    data['docProps/core.xml']=E.tostring(core,xml_declaration=True,encoding='UTF-8',standalone=True)
    app=E.fromstring(data['docProps/app.xml'])
    for x in list(app):
        if E.QName(x).localname in ['Company','Manager','Pages','Words','Characters','CharactersWithSpaces','TotalTime']: app.remove(x)
    data['docProps/app.xml']=E.tostring(app,xml_declaration=True,encoding='UTF-8',standalone=True)
    out=OUT/('FemFedora_ICIICE2027_'+lang+'.docx')
    with ZipFile(out,'w',ZIP_DEFLATED) as target:
        for n,b in data.items():target.writestr(n,b)
    preserve=['word/styles.xml','word/numbering.xml','word/header1.xml','word/theme/theme1.xml','word/webSettings.xml','word/fontTable.xml','customXml/item1.xml','customXml/itemProps1.xml','customXml/_rels/item1.xml.rels','word/footnotes.xml','word/endnotes.xml','word/settings.xml']
    assert all(data[n]==original[n] for n in preserve)
    texts=' '.join(root.xpath('//w:t/text()',namespaces=NS))
    assert '\\' not in texts, sorted(set(re.findall(r'\\\S+',texts)))
    assert all(t not in texts for t in ['Paper Title','Given Name','line 1:','Identify applicable','XXX-X','TODO'])
    if blind:
        allxml=' '.join(b.decode(errors='ignore') for n,b in data.items() if n.endswith('.xml'))
        assert not any(s.casefold() in allxml.casefold() for s in ['Tishin','Chuprina','Gelvikh','Axenova','itishinn','Bauman','AI LAB LLC','АИ ЛАБ'])
    return {'file':str(out.relative_to(BASE)),'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'references':len(refs),'images':len(images),'hyperlinks':len(links),'preserve_only_parts_unchanged':preserve,'source_sha256':hashlib.sha256(tex.encode()).hexdigest()}

if __name__=='__main__':
    reports=[build(lang) for lang in ['EN','RU','Blind']]
    (HERE/'build_report.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(reports,ensure_ascii=False,indent=2))
