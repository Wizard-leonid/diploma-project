package main

import (
	"crypto/sha256"
	"crypto/tls"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/PuerkitoBio/goquery"
)

type Document struct {
	SourceID     string  `json:"source_id"`
	SourceName   string  `json:"source_name"`
	ShortName    string  `json:"short_name"`
	Issuer       string  `json:"issuer"`
	IssuerCode   string  `json:"issuer_code"`
	DocType      string  `json:"doc_type"`
	DocNumber    string  `json:"doc_number"`
	DocDate      string  `json:"doc_date"`
	IsOutdated   bool    `json:"is_outdated"`
	SupersededBy *string `json:"superseded_by"`
	Status       string  `json:"status"`
	// IsInternal помечает документы организации. Поле пишет внутренний
	// модуль, парсеры его не создают, но обязаны сохранить при перезаписи
	// реестра, иначе документ теряет признак внутреннего.
	IsInternal  bool      `json:"is_internal,omitempty"`
	Categories  []string  `json:"categories"`
	URL         string    `json:"url,omitempty"`
	LocalPath   string    `json:"local_path,omitempty"`
	Hash        string    `json:"hash,omitempty"`
	Downloaded  bool      `json:"downloaded"`
	LastChecked time.Time `json:"last_checked,omitempty"`
	SiteUpdated time.Time `json:"site_updated,omitempty"`
}

type Metadata struct {
	Documents []Document `json:"documents"`
}

type OutdatedDoc struct {
	SourceID     string `json:"source_id"`
	Reason       string `json:"reason"`
	SupersededBy string `json:"superseded_by"`
	OutdatedDate string `json:"outdated_date"`
}

type Outdated struct {
	Outdated []OutdatedDoc `json:"outdated"`
}

type ExtraParser struct {
	BaseURL      string
	DocsDir      string
	MetadataFile string
	OutdatedFile string
	Metadata     *Metadata
	Outdated     *Outdated
	Client       *http.Client
}

func NewExtraParser(baseURL, docsDir, metadataFile string) *ExtraParser {
	tr := &http.Transport{
		TLSClientConfig: &tls.Config{InsecureSkipVerify: true},
	}
	client := &http.Client{
		Transport: tr,
		Timeout:   60 * time.Second,
	}
	return &ExtraParser{
		BaseURL:      baseURL,
		DocsDir:      docsDir,
		MetadataFile: metadataFile,
		OutdatedFile: "outdated.json",
		Metadata:     &Metadata{Documents: []Document{}},
		Outdated:     &Outdated{Outdated: []OutdatedDoc{}},
		Client:       client,
	}
}

func (p *ExtraParser) LoadMetadata() error {
	if _, err := os.Stat(p.MetadataFile); os.IsNotExist(err) {
		return nil
	}
	data, err := os.ReadFile(p.MetadataFile)
	if err != nil {
		return err
	}
	return json.Unmarshal(data, p.Metadata)
}

func (p *ExtraParser) SaveMetadata() error {
	data, err := json.MarshalIndent(p.Metadata, "", "  ")
	if err != nil {
		return err
	}
	// Пишем во временный файл рядом и переименовываем: при обрыве
	// metadata.json останется прежним, а не обрезанным.
	tmp, err := os.CreateTemp(filepath.Dir(p.MetadataFile), ".metadata-*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Chmod(tmpName, 0644); err != nil {
		return err
	}
	return os.Rename(tmpName, p.MetadataFile)
}

func (p *ExtraParser) LoadOutdated() error {
	if _, err := os.Stat(p.OutdatedFile); os.IsNotExist(err) {
		return nil
	}
	data, err := os.ReadFile(p.OutdatedFile)
	if err != nil {
		return err
	}
	return json.Unmarshal(data, p.Outdated)
}

func (p *ExtraParser) doGet(url string) (*http.Response, error) {
	req, err := http.NewRequest("GET", url, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
	req.Header.Set("Accept", "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8")
	req.Header.Set("Accept-Language", "ru-RU,ru;q=0.9")
	return p.Client.Do(req)
}

// isJunkText проверяет, похожа ли строка на мусор со страницы.
func isJunkText(text string) bool {
	t := strings.ToLower(text)

	// Блоки настроек шрифта и размера
	junkPatterns := []string{
		"интервал между буквами",
		"свернуть настройки",
		"размер шрифта",
		"доп. настройки",
		"обычная версия сайта",
		"шрифт:",
		"arial",
		"times new roman",
		"цвет:",
		"телефон доверия",
		"электронный адрес",
		"почтовый адрес",
		"большая лубянка",
		"© центр по лицензированию",
		"при использовании материалов ссылка",
		"1999 - 2026",
	}

	for _, pattern := range junkPatterns {
		if strings.Contains(t, pattern) {
			return true
		}
	}

	// Элементы навигационного меню
	menuItems := []string{
		"общие сведения",
		"лицензирование",
		"аккредитация",
		"сертификация",
		"ввоз/вывоз",
		"нотификация",
		"карта сайта",
	}

	if len(text) < 50 {
		for _, item := range menuItems {
			if t == item {
				return true
			}
		}
	}

	return false
}

func (p *ExtraParser) scrapeFSBInfo() error {
	pages := []string{
		"common.htm",
		"license.htm",
		"accred.htm",
		"certification.htm",
		"in-out.htm",
		"notif.htm",
	}

	var allMarkdown strings.Builder
	allMarkdown.WriteString("# Сводная информация с сайта Центра по лицензированию, сертификации и защите государственной тайны ФСБ России\n\n")
	allMarkdown.WriteString(fmt.Sprintf("*Дата индексации: %s*\n\n", time.Now().Format("02.01.2006")))
	allMarkdown.WriteString("---\n\n")

	for _, page := range pages {
		pageURL := p.BaseURL + page
		resp, err := p.doGet(pageURL)
		if err != nil {
			continue
		}

		doc, err := goquery.NewDocumentFromReader(resp.Body)
		resp.Body.Close()
		if err != nil {
			continue
		}

		var pageText strings.Builder
		doc.Find("h1, h2, h3, h4, p, li").Each(func(i int, s *goquery.Selection) {
			if s.Parent().Is("nav") || s.Parent().Is("footer") || s.Parent().Is("header") {
				return
			}
			text := strings.TrimSpace(s.Text())
			if text == "" {
				return
			}

			if isJunkText(text) {
				return
			}

			nodeName := s.Get(0).Data
			switch nodeName {
			case "h1":
				pageText.WriteString("# " + text + "\n\n")
			case "h2":
				pageText.WriteString("## " + text + "\n\n")
			case "h3":
				pageText.WriteString("### " + text + "\n\n")
			case "h4":
				pageText.WriteString("#### " + text + "\n\n")
			case "li":
				pageText.WriteString("- " + text + "\n")
			case "p":
				pageText.WriteString(text + "\n\n")
			}
		})

		if strings.TrimSpace(pageText.String()) != "" {
			allMarkdown.WriteString(fmt.Sprintf("## Раздел: %s\n\n", strings.TrimSuffix(page, ".htm")))
			allMarkdown.WriteString(pageText.String())
			allMarkdown.WriteString("\n---\n\n")
		}
	}

	if allMarkdown.Len() > 0 {
		todayStr := time.Now().Format("2006-01-02")
		filename := fmt.Sprintf("fsb-info-%s.md", todayStr)
		filePath := filepath.Join(p.DocsDir, filename)

		if _, err := os.Stat(filePath); os.IsNotExist(err) {
			if err := os.WriteFile(filePath, []byte(allMarkdown.String()), 0644); err != nil {
				return fmt.Errorf("ошибка сохранения fsb-info: %v", err)
			}
			log.Printf("✓ Сохранен сводный текстовый файл: %s", filename)
		} else {
			log.Printf("○ Сводный текстовый файл за сегодня уже существует: %s", filename)
		}

		// Добавление в метаданные
		hash, _ := hashFile(filePath)
		sourceID := fmt.Sprintf("fsb-info-%s", strings.ReplaceAll(todayStr, "-", "_"))

		// Проверяем, нет ли уже в метаданных
		alreadyExists := false
		for _, doc := range p.Metadata.Documents {
			if doc.SourceID == sourceID {
				alreadyExists = true
				break
			}
		}

		if !alreadyExists {
			docEntry := Document{
				SourceID:    sourceID,
				SourceName:  "Сводная информация с сайта Центра по лицензированию, сертификации и защите государственной тайны ФСБ России",
				ShortName:   "Сводная информация ЦЛСЗ ФСБ России",
				Issuer:      "ФСБ России",
				IssuerCode:  "fsb",
				DocType:     "Сводный информационный документ",
				DocDate:     todayStr,
				Status:      "действующий",
				Categories:  []string{"общее", "ТЗИ", "шифрование", "лицензирование"},
				URL:         p.BaseURL,
				LocalPath:   filePath,
				Hash:        hash,
				Downloaded:  true,
				LastChecked: time.Now(),
			}
			p.Metadata.Documents = append(p.Metadata.Documents, docEntry)
			if err := p.SaveMetadata(); err != nil {
				log.Printf("  ⚠ Ошибка сохранения метаданных для fsb-info: %v", err)
			} else {
				log.Printf("✓ Добавлены метаданные для: %s", sourceID)
			}
		} else {
			log.Printf("○ Запись уже есть в метаданных: %s", sourceID)
		}
	}
	return nil
}

// Документы с правового сайта, которых нет или не всегда есть на сайтах
// ФСТЭК, ФСБ и Росстандарта. Часть из них относится к лицензированию,
// остальные закрывают пробелы в базе: персональные данные, подпись, КИИ,
// коммерческая тайна.
var targetDocuments = []struct {
	url  string
	name string
}{
	{
		url:  "https://legalacts.ru/doc/postanovlenie-pravitelstva-rf-ot-16042012-n-313/",
		name: `Постановление Правительства РФ от 16.04.2012 N 313 (ред. от 28.08.2026) "Об утверждении Положения о лицензировании деятельности по разработке, производству, распространению шифровальных (криптографических) средств, информационных систем и телекоммуникационных систем, защищенных с использованием шифровальных (криптографических) средств, выполнению работ, оказанию услуг в области шифрования информации, техническому обслуживанию шифровальных (криптографических) средств, информационных систем и телекоммуникационных систем, защищенных с использованием шифровальных (криптографических) средств (за исключением случая, если техническое обслуживание шифровальных (криптографических) средств, информационных систем и телекоммуникационных систем, защищенных с использованием шифровальных (криптографических) средств, осуществляется для обеспечения собственных нужд юридического лица или индивидуального предпринимателя)"`,
	},
	{
		url:  "https://legalacts.ru/doc/postanovlenie-pravitelstva-rf-ot-12042012-n-287/",
		name: `Постановление Правительства РФ от 12.04.2012 N 287 (ред. от 03.02.2023) "Об утверждении Положения о лицензировании деятельности по разработке, производству, реализации и приобретению в целях продажи специальных технических средств, предназначенных для негласного получения информации"`,
	},
	{
		url:  "https://legalacts.ru/doc/postanovlenie-pravitelstva-rf-ot-16042012-n-314/",
		name: `Постановление Правительства РФ от 16.04.2012 N 314 (ред. от 03.02.2023) "Об утверждении Положения о лицензировании деятельности по выявлению электронных устройств, предназначенных для негласного получения информации (за исключением случая, если указанная деятельность осуществляется для обеспечения собственных нужд юридического лица или индивидуального предпринимателя)"`,
	},
	{
		url:  "https://legalacts.ru/doc/postanovlenie-pravitelstva-rf-ot-01112012-n-1119/",
		name: `Постановление Правительства РФ от 01.11.2012 N 1119 "Об утверждении требований к защите персональных данных при их обработке в информационных системах персональных данных"`,
	},
	{
		url:  "https://legalacts.ru/doc/postanovlenie-pravitelstva-rf-ot-21032012-n-211/",
		name: `Постановление Правительства РФ от 21.03.2012 N 211 (ред. от 15.04.2019) "Об утверждении перечня мер, направленных на обеспечение выполнения обязанностей, предусмотренных Федеральным законом "О персональных данных" и принятыми в соответствии с ним нормативными правовыми актами, операторами, являющимися государственными или муниципальными органами"`,
	},
	{
		url:  "https://legalacts.ru/doc/postanovlenie-pravitelstva-rf-ot-15092008-n-687/",
		name: `Постановление Правительства РФ от 15.09.2008 N 687 (ред. от 18.01.2025) "Об утверждении Положения об особенностях обработки персональных данных, осуществляемой без использования средств автоматизации"`,
	},
	{
		url:  "https://legalacts.ru/doc/postanovlenie-pravitelstva-rf-ot-08062019-n-743-ob-utverzhdenii/",
		name: `Постановление Правительства РФ от 08.06.2019 N 743 "Об утверждении Правил подготовки и использования ресурсов единой сети электросвязи Российской Федерации для обеспечения функционирования значимых объектов критической информационной инфраструктуры"`,
	},
	{
		url:  "https://legalacts.ru/doc/FZ-ob-jelektronnoj-podpisi/",
		name: `Федеральный закон от 06.04.2011 N 63-ФЗ (ред. от 31.07.2025) "Об электронной подписи"`,
	},
	{
		url:  "https://legalacts.ru/doc/federalnyi-zakon-ot-29072004-n-98-fz-o/",
		name: `Федеральный закон от 29.07.2004 N 98-ФЗ (ред. от 08.08.2024) "О коммерческой тайне"`,
	},
	{
		url:  "https://legalacts.ru/doc/ukaz-prezidenta-rf-ot-01052022-n-250-o-dopolnitelnykh/",
		name: `Указ Президента РФ от 01.05.2022 N 250 (ред. от 13.06.2024) "О дополнительных мерах по обеспечению информационной безопасности Российской Федерации"`,
	},
	{
		url:  "https://legalacts.ru/doc/ukaz-prezidenta-rf-ot-30032022-n-166-o-merakh/",
		name: `Указ Президента РФ от 30.03.2022 N 166 (ред. от 07.04.2025) "О мерах по обеспечению технологической независимости и безопасности критической информационной инфраструктуры Российской Федерации"`,
	},
	{
		url:  "https://legalacts.ru/doc/prikaz-fsb-rf-ot-09022005-n-66/",
		name: `Приказ ФСБ России от 09.02.2005 N 66 (ред. от 12.04.2010) "Об утверждении Положения о разработке, производстве, реализации и эксплуатации шифровальных (криптографических) средств защиты информации (Положение ПКЗ-2005)"`,
	},
	{
		url:  "https://legalacts.ru/doc/prikaz-fsb-rossii-ot-19062019-n-282-ob-utverzhdenii/",
		name: `Приказ ФСБ России от 19.06.2019 N 282 (ред. от 07.07.2022) "Об утверждении Порядка информирования ФСБ России о компьютерных инцидентах, реагирования на них, принятия мер по ликвидации последствий компьютерных атак, проведенных в отношении значимых объектов критической информационной инфраструктуры Российской Федерации"`,
	},
	{
		url:  "https://legalacts.ru/doc/prikaz-fsb-rossii-ot-24102022-n-524-ob-utverzhdenii/",
		name: `Приказ ФСБ России от 24.10.2022 N 524 "Об утверждении Требований о защите информации, содержащейся в государственных информационных системах, с использованием шифровальных (криптографических) средств"`,
	},
}

func (p *ExtraParser) processTargetDocuments(extraSources []extraSource) error {
	savedCount, skippedCount := 0, 0

	for _, target := range targetDocuments {
		fullName := cleanText(target.name)
		docDateStr := ExtractDocDate(fullName)
		sourceID := GenerateSourceID(fullName, docDateStr)
		filename := sourceID + ".md"
		localPath := filepath.Join(p.DocsDir, filename)

		fileExists := false
		if _, err := os.Stat(localPath); err == nil {
			fileExists = true
		}

		inMetadata := false
		for _, existing := range p.Metadata.Documents {
			if existing.SourceID == sourceID {
				inMetadata = true
				break
			}
		}

		if fileExists && inMetadata {
			log.Printf("○ Уже существует и в метаданных: %s", sourceID)
			skippedCount++
			continue
		}

		if fileExists && !inMetadata {
			log.Printf(" Файл существует на диске, но нет в метаданных. Добавляем запись: %s", sourceID)
			hash, _ := hashFile(localPath)
			p.addDocumentToMetadata(target, fullName, docDateStr, sourceID, localPath, hash)
			savedCount++
			continue
		}

		if !fileExists {
			log.Printf(" Загрузка нового документа: %s", sourceID)
			mdContent, err := p.extractDocumentMarkdown(target.url)
			if err != nil {
				log.Printf("  ✗ Ошибка извлечения текста: %v", err)
				continue
			}
			if strings.TrimSpace(mdContent) == "" {
				log.Printf("  ⚠ Не удалось извлечь текст со страницы")
				continue
			}

			if err := os.WriteFile(localPath, []byte(mdContent), 0644); err != nil {
				log.Printf("  ✗ Ошибка сохранения файла: %v", err)
				continue
			}

			hash, _ := hashFile(localPath)
			p.addDocumentToMetadata(target, fullName, docDateStr, sourceID, localPath, hash)
			savedCount++
			time.Sleep(300 * time.Millisecond)
		}
	}

	log.Printf("\nИтого по целевым документам: добавлено/обновлено %d, пропущено %d", savedCount, skippedCount)

	// Внешний список: то, чего нет в базе, но что требуется по перечню.
	pendingCount := 0
	for _, source := range extraSources {
		fullName := cleanText(source.Name)
		if strings.TrimSpace(source.URL) == "" {
			pendingCount++
			log.Printf("· Нет ссылки, документ ждёт источника: %s", fullName)
			continue
		}

		docDateStr := ExtractDocDate(fullName)
		sourceID := GenerateSourceID(fullName, docDateStr)

		inMetadata := false
		for _, existing := range p.Metadata.Documents {
			if existing.SourceID == sourceID {
				inMetadata = true
				break
			}
		}
		if inMetadata {
			log.Printf("○ Уже в базе: %s", sourceID)
			skippedCount++
			continue
		}

		localPath := filepath.Join(p.DocsDir, sourceID+".md")
		if _, err := os.Stat(localPath); err == nil {
			hash, _ := hashFile(localPath)
			p.addDocumentToMetadata(struct{ url, name string }{source.URL, source.Name}, fullName, docDateStr, sourceID, localPath, hash)
			savedCount++
			continue
		}

		log.Printf(" Загрузка: %s", sourceID)
		mdContent, err := p.extractDocumentMarkdown(source.URL)
		if err != nil {
			log.Printf("  ✗ Ошибка извлечения текста: %v", err)
			pendingCount++
			continue
		}
		if strings.TrimSpace(mdContent) == "" {
			log.Printf("  ⚠ Текст не извлечён, документ ждёт источника")
			pendingCount++
			continue
		}
		if err := os.WriteFile(localPath, []byte(mdContent), 0644); err != nil {
			log.Printf("  ✗ Ошибка сохранения: %v", err)
			continue
		}
		hash, _ := hashFile(localPath)
		p.addDocumentToMetadata(struct{ url, name string }{source.URL, source.Name}, fullName, docDateStr, sourceID, localPath, hash)
		savedCount++
		time.Sleep(300 * time.Millisecond)
	}

	log.Printf("Итого по внешнему списку: добавлено %d, ждут источника %d", savedCount, pendingCount)
	return nil
}

func (p *ExtraParser) addDocumentToMetadata(target struct{ url, name string }, fullName, docDateStr, sourceID, localPath, hash string) {
	// Проверяем, нет ли уже такого SourceID
	for _, existing := range p.Metadata.Documents {
		if existing.SourceID == sourceID {
			log.Printf("  ○ Запись уже есть в метаданных: %s", sourceID)
			return
		}
	}

	issuer, issuerCode := ExtractIssuer(fullName)
	supersededBy := p.checkSuperseded(sourceID)
	status := "действующий"
	isOutdated := false
	if supersededBy != nil {
		isOutdated = true
		status = "утратил силу"
	}

	docEntry := Document{
		SourceID:     sourceID,
		SourceName:   target.name,
		ShortName:    target.name,
		Issuer:       issuer,
		IssuerCode:   issuerCode,
		DocType:      ExtractDocType(fullName),
		DocNumber:    ExtractDocNumber(fullName),
		DocDate:      docDateStr,
		IsOutdated:   isOutdated,
		SupersededBy: supersededBy,
		Status:       status,
		Categories:   ExtractCategories(fullName),
		URL:          target.url,
		LocalPath:    localPath,
		Hash:         hash,
		Downloaded:   true,
		LastChecked:  time.Now(),
	}

	p.Metadata.Documents = append(p.Metadata.Documents, docEntry)
	if err := p.SaveMetadata(); err != nil {
		log.Printf("  ⚠ Ошибка сохранения метаданных: %v", err)
	} else {
		log.Printf("  ✓ Успешно добавлено в метаданные: %s (Категории: %v)", sourceID, docEntry.Categories)
	}
}

func (p *ExtraParser) extractDocumentMarkdown(url string) (string, error) {
	resp, err := p.doGet(url)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	doc, err := goquery.NewDocumentFromReader(resp.Body)
	if err != nil {
		return "", err
	}

	var md strings.Builder
	title := strings.TrimSpace(doc.Find("h1").First().Text())
	if title != "" {
		md.WriteString("# " + title + "\n\n")
	}

	// У Контур.Экстерн текст документа лежит в #js-doc-frame, у legalacts
	// в .document-content. Остальные сайты разбираем как есть.
	content := doc.Find("#js-doc-frame").First()
	if content.Length() == 0 {
		// Викитека отдаёт текст в #mw-content-text, без этого в индекс
		// попадут боковое меню и навигация.
		content = doc.Find("#mw-content-text, .mw-parser-output").First()
	}
	if content.Length() == 0 {
		// Страницы отдельных статей кодексов на legalacts: текст лежит
		// в .main-center-block-article-text, без этого селектора в индекс
		// попадут меню и списки соседних статей.
		content = doc.Find(".main-center-block-article-text").First()
	}
	if content.Length() == 0 {
		content = doc.Find(".document-content, .doc-body, body").First()
	}
	content.Find("script, style, nav, footer, header, .sidebar, .menu, .copyright, .doc_header, .doc_header-wrapper").Remove()
	// Служебные блоки Викитеки: ссылки на сестринские проекты, оглавление,
	// правки разделов и категории. Без этого они попадают в текст документа.
	content.Find(".sistersitebox, .navbox, .mw-editsection, #toc, .printfooter, .catlinks, .mw-jump-link, #extra_nav, .searchaux, .ws-noexport").Remove()

	// Таблицы разбираем отдельно: в нормативных документах они несут основную
	// нагрузку, а обычный обход p/li их пропускает.
	content.Find("table").Each(func(_ int, table *goquery.Selection) {
		table.Find("tr").Each(func(_ int, row *goquery.Selection) {
			var cells []string
			row.Find("td, th").Each(func(_ int, cell *goquery.Selection) {
				text := strings.Join(strings.Fields(cell.Text()), " ")
				cells = append(cells, text)
			})
			// В вёрстке Контура встречаются служебные таблицы из стрелок
			// и пустых ячеек: они не несут текста и только засоряют индекс.
			filled := 0
			clean := make([]string, 0, len(cells))
			for _, cell := range cells {
				if cell == "" || cell == "<" || cell == ">" || cell == "&lt;" || cell == "&gt;" {
					continue
				}
				clean = append(clean, cell)
				filled++
			}
			if filled >= 2 && len(strings.Join(clean, "")) >= 12 {
				md.WriteString("| " + strings.Join(clean, " | ") + " |\n")
			}
		})
		md.WriteString("\n")
	})

	content.Find("h1, h2, h3, h4, h5, h6, p, li").Each(func(i int, s *goquery.Selection) {
		if s.Parent().Is("p, li, h1, h2, h3, h4, h5, h6") {
			return
		}
		text := strings.TrimSpace(s.Text())
		if text == "" {
			return
		}
		nodeName := s.Get(0).Data
		switch nodeName {
		case "h1":
			if i == 0 {
				return
			}
			md.WriteString("# " + text + "\n\n")
		case "h2":
			md.WriteString("## " + text + "\n\n")
		case "h3":
			md.WriteString("### " + text + "\n\n")
		case "h4":
			md.WriteString("#### " + text + "\n\n")
		case "li":
			md.WriteString("- " + text + "\n")
		case "p":
			md.WriteString(text + "\n\n")
		}
	})

	return md.String(), nil
}

func cleanText(s string) string {
	s = strings.ReplaceAll(s, "", "")
	s = strings.ReplaceAll(s, "\x00", "")
	re := regexp.MustCompile(`[<>:"/\\|?*\x00-\x1F]`)
	s = re.ReplaceAllString(s, " ")
	s = strings.Join(strings.Fields(s), " ")
	return strings.TrimSpace(s)
}

// issuerRule описывает, как узнать ведомство по названию документа.
type issuerRule struct {
	needles []string
	name    string
	code    string
}

// Порядок в списке не важен: выбирается правило, чей маркер встретился
// в названии раньше остальных. Это важно для названий вида
// "Приказ ФСБ России ... о внесении изменений в приказ ФСТЭК России":
// издатель - тот, кто указан первым.
var issuerRules = []issuerRule{
	{[]string{"федеральный закон", "закон российской федерации", "кодекс российской федерации", "кодекс российской"}, "Российская Федерация", "rf"},
	{[]string{"указ президента"}, "Президент РФ", "president"},
	{[]string{"постановление правительства"}, "Правительство РФ", "government"},
	{[]string{"фстэк"}, "ФСТЭК России", "fstek"},
	{[]string{"фсб"}, "ФСБ России", "fsb"},
	{[]string{"минцифры", "минкомсвязи", "министерства цифрового развития"}, "Минцифры России", "digital"},
	{[]string{"роскомнадзор"}, "Роскомнадзор", "rkn"},
	{[]string{"минтранс"}, "Минтранс России", "mintrans"},
	{[]string{"минпромторг"}, "Минпромторг России", "minpromtorg"},
	{[]string{"минобрнауки", "министерства науки и высшего"}, "Минобрнауки России", "minobrnauki"},
	{[]string{"минобороны", "министра обороны"}, "Минобороны России", "mil"},
	{[]string{"фадн", "по делам национальностей"}, "ФАДН России", "fadn"},
	{[]string{"гусп", "специальных программ президента"}, "ГУСП", "gusp"},
	{[]string{"управления делами президента"}, "Управление делами Президента РФ", "udp"},
	{[]string{"следственного комитета"}, "СК России", "sk"},
	{[]string{"фнс", "налоговой службы"}, "ФНС России", "fns"},
	{[]string{"банк россии", "банком россии", "банка россии"}, "Банк России", "cbr"},
	{[]string{"росфинмониторинг"}, "Росфинмониторинг", "rosfinmonitoring"},
	{[]string{"фапси"}, "ФАПСИ", "fapsi"},
	{[]string{"верховного суда"}, "Верховный Суд РФ", "vs"},
	{[]string{"минэнерго"}, "Минэнерго России", "minenergo"},
	{[]string{"минтруд"}, "Минтруд России", "mintrud"},
	{[]string{"минздрав"}, "Минздрав России", "minzdrav"},
}

// detectIssuer возвращает название ведомства и его код для source_id.
func detectIssuer(title string) (string, string) {
	s := strings.ToLower(cleanText(title))
	bestPos := -1
	bestName, bestCode := "", ""
	for _, rule := range issuerRules {
		for _, needle := range rule.needles {
			pos := strings.Index(s, needle)
			if pos >= 0 && (bestPos == -1 || pos < bestPos) {
				bestPos, bestName, bestCode = pos, rule.name, rule.code
			}
		}
	}
	if bestCode == "" {
		return "Иной орган власти", "regulator"
	}
	return bestName, bestCode
}

func GenerateSourceID(title string, docDate string) string {
	s := cleanText(title)
	s = strings.ToLower(s)
	_, issuer := detectIssuer(title)

	docType := "doc"
	if strings.Contains(s, "федеральный закон") {
		docType = "fz"
	} else if strings.Contains(s, "закон российской федерации") || strings.Contains(s, "закон рф") {
		docType = "law"
	} else if strings.Contains(s, "указ президента") {
		docType = "ukaz"
	} else if strings.Contains(s, "постановление правительства") {
		docType = "decree"
	} else if strings.Contains(s, "методические рекомендации") || strings.Contains(s, "методические указания") {
		// Проверяем раньше приказа: в названии рекомендаций часто стоит
		// «по применению приказа N 996», и документ иначе получает чужой номер.
		docType = "method"
	} else if strings.Contains(s, "приказ") {
		docType = "order"
	}

	docNumber := ""
	// Отдельные статьи кодексов: «Статья 272», «Статья 13.11». Без этого
	// номер не извлекается и документ получает идентификатор из хеша названия.
	if m := regexp.MustCompile(`(?i)статья\s+([\d.]+)`).FindStringSubmatch(title); len(m) > 1 {
		docType = "article"
		docNumber = "st-" + strings.ReplaceAll(m[1], ".", "-")
	}
	patterns := []string{
		`(?i)N\s+([\d\-A-Za-z/]+)`,
		`(?i)№\s*([\d\-A-Za-z/]+)`,
		`(?i)(\d+-фз)`,
	}
	for _, pattern := range patterns {
		re := regexp.MustCompile(pattern)
		matches := re.FindStringSubmatch(s)
		if len(matches) > 1 {
			docNumber = strings.ReplaceAll(matches[1], "/", "-")
			break
		}
	}

	// Рекомендации по применению чужого приказа нумеруются датой утверждения,
	// иначе их идентификатор совпадёт с идентификатором самого приказа.
	if docType == "method" && strings.Contains(s, "по применению") {
		docNumber = ""
	}

	if docNumber != "" {
		// Номер может прийти с хвостовым дефисом: «63-ФЗ» режется по «ф»,
		// поэтому подчищаем края и заодно убираем суффикс «ФЗ» у законов
		docNumber = strings.Trim(docNumber, "-")
		if docType == "fz" {
			docNumber = strings.TrimSuffix(strings.ToLower(docNumber), "фз")
			docNumber = strings.Trim(docNumber, "-")
		}
		return fmt.Sprintf("%s-%s-%s", issuer, docType, docNumber)
	} else if docDate != "" {
		dateClean := strings.ReplaceAll(docDate, "-", "_")
		return fmt.Sprintf("%s-%s-%s", issuer, docType, dateClean)
	}
	h := sha256.Sum256([]byte(title))
	return fmt.Sprintf("%s-%s-%s", issuer, docType, hex.EncodeToString(h[:])[:8])
}

func ExtractIssuer(title string) (string, string) {
	return detectIssuer(title)
}

func ExtractDocType(title string) string {
	s := strings.ToLower(title)
	if strings.Contains(s, "федеральный закон") {
		return "ФЗ"
	}
	if strings.Contains(s, "закон российской федерации") || strings.Contains(s, "закон рф") {
		return "Закон РФ"
	}
	if strings.Contains(s, "указ президента") {
		return "Указ"
	}
	if strings.Contains(s, "постановление правительства") {
		return "Постановление"
	}
	if strings.Contains(s, "методические рекомендации") || strings.Contains(s, "методические указания") {
		return "Методические рекомендации"
	}
	if strings.Contains(s, "приказ") {
		return "Приказ"
	}
	return "Документ"
}

func ExtractDocNumber(title string) string {
	s := strings.ToLower(title)
	reFz := regexp.MustCompile(`(?i)(\d+)\s*-?\s*фз`)
	if matches := reFz.FindStringSubmatch(s); len(matches) > 1 {
		return matches[1]
	}
	patterns := []string{
		`(?i)N\s+([\d\-]+)`,
		`(?i)№\s*([\d\-]+)`,
	}
	for _, pattern := range patterns {
		re := regexp.MustCompile(pattern)
		matches := re.FindStringSubmatch(s)
		if len(matches) > 1 {
			return strings.TrimRight(matches[1], "-")
		}
	}
	return ""
}

func ExtractDocDate(title string) string {
	// У названий с правового сайта дата обычно цифрами: «от 01.11.2012»
	reNum := regexp.MustCompile(`от\s+(\d{1,2})\.(\d{1,2})\.(\d{4})`)
	if m := reNum.FindStringSubmatch(title); len(m) == 4 {
		return fmt.Sprintf("%s-%02s-%02s", m[3], m[2], m[1])
	}

	// Документы, утверждённые ведомством, датируются иначе: «(утв. 15.02.2008
	// ФСТЭК РФ)» или «утв. 15 февраля 2008 г.».
	reUty := regexp.MustCompile(`утв\.?[^0-9]{0,40}(\d{1,2})\.(\d{1,2})\.(\d{4})`)
	if m := reUty.FindStringSubmatch(title); len(m) == 4 {
		return fmt.Sprintf("%s-%02s-%02s", m[3], m[2], m[1])
	}
	reUtyWords := regexp.MustCompile(`утв\.?[^0-9]{0,40}(\d{1,2})\s+(\w+)\s+(\d{4})`)
	if m := reUtyWords.FindStringSubmatch(title); len(m) == 4 {
		months := map[string]string{
			"января": "01", "февраля": "02", "марта": "03", "апреля": "04",
			"мая": "05", "июня": "06", "июля": "07", "августа": "08",
			"сентября": "09", "октября": "10", "ноября": "11", "декабря": "12",
		}
		if month, ok := months[strings.ToLower(m[2])]; ok {
			return fmt.Sprintf("%s-%s-%02s", m[3], month, m[1])
		}
	}

	re := regexp.MustCompile(`от\s+(\d{1,2})\s+(\w+)\s+(\d{4})`)
	matches := re.FindStringSubmatch(title)
	if len(matches) == 4 {
		monthMap := map[string]string{
			"января": "01", "февраля": "02", "марта": "03", "апреля": "04",
			"мая": "05", "июня": "06", "июля": "07", "августа": "08",
			"сентября": "09", "октября": "10", "ноября": "11", "декабря": "12",
		}
		if month, ok := monthMap[strings.ToLower(matches[2])]; ok {
			return fmt.Sprintf("%s-%s-%02s", matches[3], month, matches[1])
		}
	}
	return ""
}

func ExtractCategories(title string) []string {
	s := strings.ToLower(title)
	categories := []string{}
	categoryMap := []struct {
		keywords []string
		category string
	}{
		{[]string{"персональных данных", "персональные данные", "персональными данными"}, "персональные данные"},
		{[]string{"критической информационной инфраструктуры"}, "КИИ"},
		{[]string{"компьютерных инцидентах", "компьютерных атак", "госсопка"}, "инциденты"},
		{[]string{"государственной тайне", "государственную тайну", "государственная тайна"}, "государственная тайна"},
		{[]string{"коммерческой тайне", "коммерческую тайну", "коммерческая тайна"}, "коммерческая тайна"},
		{[]string{"электронной подписи", "электронная подпись"}, "электронная подпись"},
		{[]string{"лицензировани"}, "лицензирование"},
		{[]string{"сертификаци"}, "сертификация"},
		{[]string{"экспортного контроля"}, "экспортный контроль"},
		{[]string{"межсетевых экран", "антивирусн", "средств защиты информации"}, "СЗИ"},
		{[]string{"государственных информационных систем"}, "ГИС"},
		{[]string{"информационных систем"}, "ИС"},
		{[]string{"технической защит", "защите информации"}, "ТЗИ"},
		{[]string{"угроз безопасности"}, "угрозы"},
		{[]string{"уязвимост"}, "уязвимости"},
		{[]string{"аттестац"}, "аттестация"},
		{[]string{"шифровальн", "криптографическ"}, "шифрование"},
		{[]string{"специальных технических средств", "негласного получения"}, "СТС"},
	}
	for _, item := range categoryMap {
		for _, keyword := range item.keywords {
			if strings.Contains(s, keyword) {
				categories = append(categories, item.category)
				break
			}
		}
	}
	if len(categories) == 0 {
		categories = append(categories, "общее")
	}
	return categories
}

func (p *ExtraParser) checkSuperseded(sourceID string) *string {
	for _, od := range p.Outdated.Outdated {
		if od.SourceID == sourceID && od.SupersededBy != "" {
			return &od.SupersededBy
		}
	}
	return nil
}

func hashFile(path string) (string, error) {
	file, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer file.Close()
	hash := sha256.New()
	if _, err := io.Copy(hash, file); err != nil {
		return "", err
	}
	return hex.EncodeToString(hash.Sum(nil)), nil
}

// extraSource - документ, который нужно догрузить в базу.
// Список ведётся в extra_sources.json рядом с парсером.
type extraSource struct {
	// URL страницы с полным текстом. Пусто - ссылку ещё нужно найти,
	// такой документ пропускается и попадает в отчёт.
	URL string `json:"url"`
	// Название документа в том виде, как оно должно попасть в реестр.
	Name string `json:"name"`
	// Ссылка из презентации научного руководителя: не источник текста,
	// а справка, откуда документ взялся.
	PresentationURL string `json:"presentation_url,omitempty"`
}

// loadExtraSources читает список недостающих документов.
// Если файла нет, возвращает пустой список: парсер работает только
// с встроенным набором.
func loadExtraSources(path string) ([]extraSource, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	var sources []extraSource
	if err := json.Unmarshal(data, &sources); err != nil {
		return nil, fmt.Errorf("разбор %s: %w", filepath.Base(path), err)
	}
	return sources, nil
}

func main() {
	currentDir, err := os.Getwd()
	if err != nil {
		log.Fatalf("Не удалось определить текущую директорию: %v", err)
	}

	rootDir := filepath.Join(currentDir, "..")
	docsDir := filepath.Join(rootDir, "legal_docs")
	metadataFile := filepath.Join(currentDir, "metadata.json")

	if err := os.MkdirAll(docsDir, 0755); err != nil {
		log.Fatalf("Ошибка создания директории: %v", err)
	}

	parser := NewExtraParser("https://legalacts.ru/", docsDir, metadataFile)

	extraSources, err := loadExtraSources(filepath.Join(currentDir, "extra_sources.json"))
	if err != nil {
		log.Printf("Не удалось загрузить extra_sources.json: %v", err)
	}
	if len(extraSources) > 0 {
		log.Printf("Во внешнем списке документов: %d", len(extraSources))
	}

	// Загружаем существующие метаданные
	if err := parser.LoadMetadata(); err != nil {
		log.Printf("Не удалось загрузить метаданные: %v", err)
	}
	if err := parser.LoadOutdated(); err != nil {
		log.Printf("Не удалось загрузить outdated.json: %v", err)
	}

	log.Println("=== Догрузка недостающих документов ===")

	// Сводку страниц сайта ФСБ (scrapeFSBInfo) не собираем: это перечень
	// ссылок, не нормативный документ. Его роль теперь выполняет navigator.md,
	// где собраны сведения обо всех документах базы.
	//
	// if err := parser.scrapeFSBInfo(); err != nil {
	// 	log.Printf("Предупреждение при сборе информации ФСБ: %v", err)
	// }

	if err := parser.processTargetDocuments(extraSources); err != nil {
		log.Fatalf("Ошибка обработки целевых документов: %v", err)
	}

	log.Println("=== Готово! ===")
}
