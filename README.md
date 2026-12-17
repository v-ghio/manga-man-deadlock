# Homem Manga (Kelvin — Biris / "Pé Grande da Manga") — Mod para Deadlock

Skin completa e overhaul visual de habilidades, interface e modelagem 3D do **Kelvin** para **Deadlock** (Source 2), pronta para instalação via **Deadlock Mod Manager** e estruturada para desenvolvimento colaborativo.

![Resumo do Mod Homem Manga](previews/final_summary_sheet.png)

## O que a skin inclui

### Personagem & Modelo 3D
- **Rosto 3D esculpido (`kelvin.vmdl_c`, LOD0 / LOD1 / LOD2)**: malha da cabeça remodelada com maxilar afinado, cavanhaque compacto, bigode repartido, cabelo ondulado e mapas `Normal` + `AO` suavizados.
- **Visual "Pé Grande da Manga"**: capa laranja vibrante, roupa verde com **a mangueira podre do Biris** pintada como uma árvore só (o tronco sobe por uma perna, já ficando branco de podre, com orelhas-de-pau; os galhos se abrem pelo peito e pelas costas, com poucas folhas e poucas mangas, uma delas podre com mosquinhas), mochila com tanques em formato de manga madura, apetrechos de manga no cinto/peito e botas peludas com respingos de suco.
- **Arma de boneco de madeira ("Nariz de mentiroso", `kelvin.vmdl_c`, LOD0 / LOD1 / LOD2)**: o corpo da arma vira madeira clara envernizada com um rosto de boneco entalhado dos dois lados (olho redondo, sobrancelha, bochecha rosada, sorriso com a linha da articulação). Do cano sai um **nariz de madeira bem comprido** que curva pra cima, com raminhos e folhas brotando e **duas mangas penduradas na ponta**. Os tiros e o clarão saem da ponta do nariz.

![Arma de boneco com nariz de mentiroso](previews/pinocchio_gun_3d.png)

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

## Como instalar (para jogar)

1. Baixe **`Homem_Manga_Kelvin_DMM.zip`** na aba [**Releases (`v1.0.0`)**](https://github.com/v-ghio/manga-man-deadlock/releases/tag/v1.0.0) deste repositório.
2. Abra o **Deadlock Mod Manager**, importe o arquivo `.zip` e ative o mod.
3. *(Instalação manual alternativa)* Baixe o `pak99_dir.vpk` da Release e coloque em `Deadlock\game\citadel\addons\`.

---

## Como trabalhar junto neste projeto (Ambiente de Desenvolvimento)

Qualquer pessoa com o **Deadlock** instalado na Steam pode clonar o repositório, editar texturas, ícones, partículas ou modelagem 3D e recompilar o mod com 1 comando.

### 1. Clonar e instalar dependências Python
```powershell
git clone https://github.com/v-ghio/manga-man-deadlock.git
cd manga-man-deadlock
pip install -r requirements.txt
```

### 2. Baixar as 2 ferramentas externas (não versionadas no Git)
Coloque ambos os executáveis dentro da pasta `tools/`:
- **`tools/Source2Viewer-CLI.exe`** (v21.2+) — baixe em [ValveResourceFormat Releases](https://github.com/ValveResourceFormat/ValveResourceFormat/releases)
- **`tools/texconv.exe`** — baixe em [Microsoft DirectXTex Releases](https://github.com/microsoft/DirectXTex/releases)

### 3. Compilar tudo com 1 comando
O projeto detecta automaticamente onde o Deadlock está instalado pela Steam (`libraryfolders.vdf`). Caso esteja em um diretório fora do padrão, defina `DEADLOCK_DIR`:
```powershell
# Opcional, apenas se a detecção automática não encontrar o jogo:
# $env:DEADLOCK_DIR = "C:\Program Files (x86)\Steam\steamapps\common\Deadlock"

python build_all.py
```

O comando `build_all.py`:
1. Extrai automaticamente os arquivos base do Kelvin do `pak01_dir.vpk` local para `extracted/`.
2. Põe o nariz de madeira, os raminhos e as mangas na arma (`kelvin.vmdl_c`) e reconstrói roupa, arma, habilidades 1–4, partículas, ícones da HUD e retratos usando as artes-fonte em `assets/`.
3. Gera `dist/Homem_Manga_Kelvin_DMM.zip` e `dist/pak99_dir.vpk` e valida todos os arquivos no `Source2Viewer-CLI`.

> **Nota sobre a modelagem do rosto (`work/refs/`)**: por privacidade, as 3 fotos reais de referência (`biris_1_front.jpg`, `biris_2_profile.jpg`, `biris_3_car.jpg`) não ficam no repositório público. Sem elas, o `build_all.py` pula a etapa do rosto automaticamente e permite editar livremente roupa, habilidades, ícones e partículas. Quem for trabalhar na modelagem do rosto só precisa colocar as 3 fotos em `work/refs/` e rodar `python build_all.py`.

---

## Estrutura do Repositório

- `assets/` — artes-fonte estilizadas (tecido de galhos de mangueira da Skill 2, VFX das skills 1–3 e retratos estilizados).
- `previews/` — renders de referência do personagem, Ult e ícones da HUD.
- `build_all.py` — orquestrador completo de extração, compilação e validação.
- `tools/config.py` — caminhos portáveis e autodetecção da instalação do Deadlock.
- `tools/extract_kelvin.py` — extração dos assets base do Kelvin do `pak01_dir.vpk`.
- `tools/model_biris_face_v2.py` — decodificador `MVTX` (meshopt v1), escultura 3D nos 3 LODs de `kelvin.vmdl_c` e geração de `color`, `normal` e `AO`.
- `tools/build_outfit_textures.py` & `tools/pack_character.py` — texturas e materiais da capa laranja, roupa verde, mochila, arma e shaders NPR.
- `tools/mango_tree_art.py` — desenha a mangueira podre da roupa (tronco, orelhas-de-pau, galhos, folhas, mangas e mosquinhas) de frente e de costas; a roupa recebe o desenho pela posição 3D de cada texel, então a árvore passa pelas costuras sem quebrar. A posição de cada galho está em `_tree_front` / `_tree_back`.
- `tools/build_mango_print.py` — kit de desenho das mangas (usado pela mangueira). `python tools/build_mango_print.py --preview` ainda gera a antiga estampa só de mangas, que a roupa não usa mais.
- `tools/pinocchio_geom.py` & `tools/build_pinocchio_gun.py` — geometria do nariz, dos raminhos e das mangas e a gravação dessas peças nos 3 LODs da arma em `kelvin.vmdl_c` (presas no osso da arma; os attachments `muzzle_fx` / `muzzle_flash` vão para a ponta do nariz). Comprimento e curva do nariz: `NOSE_LENGTH` e `NOSE_CURVE` em `pinocchio_geom.py`.
- `tools/pinocchio_paint.py` — pintura da arma: madeira, rosto do boneco (posição em `FACE_EYE`, `FACE_MOUTH`...) e as texturas do nariz, das folhas e das mangas.
- `tools/build_abilities.py` — texturas, materiais, modelos e recoloração dos 125 sistemas de partículas (`.vpcf_c`) das Skills 1–4.
- `tools/build_ability_icons.py` & `tools/build_ui.py` — retratos e os 4 ícones da HUD (`137x137`).
- `tools/package_and_validate.py` — empacotamento final (`.vpk` / `.zip`) e auditoria com `Source2Viewer-CLI`.
- `tools/kv3_tool.py`, `tools/vtex_packer.py`, `tools/vpk_packer.py`, `tools/preview_3d.py` — utilitários de Binary KV3 (v4/v5), VTEX (`BC7`/`BC4`/`BGRA8888`), VPK e preview 3D.
