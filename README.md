# Homem Manga (Kelvin — Biris / "Pé Grande da Manga") — Mod para Deadlock

Skin completa e overhaul visual de habilidades, interface e modelagem 3D do **Kelvin** para **Deadlock** (Source 2), pronta para instalação via **Deadlock Mod Manager**.

![Resumo do Mod Homem Manga](previews/final_summary_sheet.png)

## O que a skin inclui

### Personagem & Modelo 3D
- **Rosto 3D esculpido (`kelvin.vmdl_c`, LOD0 / LOD1 / LOD2)**: malha da cabeça remodelada com maxilar afinado, cavanhaque compacto, bigode repartido, cabelo ondulado e mapas `Normal` + `AO` suavizados.
- **Visual "Pé Grande da Manga"**: capa laranja vibrante, roupa verde com estampa pintada à mão de galhos e folhas lanceoladas de mangueira, mochila com tanques em formato de manga madura, apetrechos de manga no cinto/peito, botas peludas com respingos de suco e arma estilizada.

### Overhaul das 4 Habilidades
- **Skill 1 — Bola de Manga (Frost Grenade)**: projétil de manga madura com efeito de respingos e poça de suco de manga no chão, aliados e inimigos.
- **Skill 2 — Caminho de Galhos de Mangueira (Ice Path)**: trilha de galhos entrelaçados, casca de árvore, folhas e manguinhas.
- **Skill 3 — Raio de Mangas Podres com Fungos (Arctic Beam)**: feixe tóxico de mangas podres, mofo e esporos fúngicos.
- **Skill 4 (Ult) — Manga Gigante (Frozen Shelter)**: domo de manga gigante laranja translúcido com pintinhas ao redor e coroa com cabo e folhas verdes no topo, sem flocos de gelo.

![Preview 3D da Ult Manga Gigante](previews/giant_mango_ult_3d.png)

### Interface (HUD & Retratos)
- **4 ícones de habilidade customizados** (`137x137` `BGRA8888`, codificação oficial Panorama com `RGB=255` e múltiplos níveis de alfa).
- **Retratos de herói e ícone de minimapa** personalizados.

![Ícones de Habilidade na HUD](previews/hud_ability_icons_preview.png)

---

## Como instalar (Deadlock Mod Manager)

1. Baixe **`Homem_Manga_Kelvin_DMM.zip`** na aba [**Releases (`v1.0.0`)**](https://github.com/v-ghio/manga-man-deadlock/releases/tag/v1.0.0) deste repositório.
2. Abra o **Deadlock Mod Manager**, importe o arquivo `.zip` e ative o mod.
3. *(Instalação manual alternativa)* Baixe o `pak99_dir.vpk` da Release e coloque em `Deadlock\game\citadel\addons\`.

---

## Como compilar a partir dos scripts (desenvolvimento)

### Pré-requisitos
- **Python 3.11+** com pacotes: `pillow`, `numpy`, `opencv-python`, `trimesh`, `scipy`, `lz4`
- Coloque os executáveis de terceiros (não versionados no Git devido ao tamanho) dentro de `tools/`:
  - [`Source2Viewer-CLI.exe`](https://github.com/ValveResourceFormat/ValveResourceFormat/releases) (v21.2+)
  - [`texconv.exe`](https://github.com/microsoft/DirectXTex/releases) (Microsoft DirectXTex)
- Instalação local do **Deadlock** (`pak01_dir.vpk`).

### Pipeline de scripts em `tools/`
- `extract_kelvin.py` — extrai os assets base do Kelvin do `pak01_dir.vpk`.
- `model_biris_face_v2.py` — decodifica `MVTX` (meshopt v1), esculpe a cabeça nos 3 LODs de `kelvin.vmdl_c` e gera `color`, `normal` e `AO`.
- `build_outfit_textures.py` — gera texturas da capa laranja, roupa verde de mangueira, mochila e arma.
- `pack_character.py` — empacota `.vtex_c` (`BC7` com `-srgbi` e `BC4`) e edita `.vmat_c` do personagem.
- `build_abilities.py` — gera texturas, materiais, modelos e recoloração dos 125 sistemas de partículas (`.vpcf_c`) das Skills 1–4.
- `build_ability_icons.py` / `build_ui.py` — gera retratos e os 4 ícones da HUD (`137x137`).
- `package_and_validate.py` — empacota `dist/pak99_dir.vpk` e `dist/Homem_Manga_Kelvin_DMM.zip` e valida todos os recursos com `Source2Viewer-CLI`.
- `kv3_tool.py`, `vtex_packer.py`, `vpk_packer.py`, `preview_3d.py` — bibliotecas auxiliares de Binary KV3 (v4/v5), VTEX, VPK e renderização 3D.
