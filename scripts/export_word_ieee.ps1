# Convert the report HTML into an IEEE-style two-column Word file, and export the PDF from it.
# Usage: export_word_ieee.ps1 <source.html> <out.docx> <out.pdf>   (called by build_report.py; needs Microsoft Word)
param([string]$Src, [string]$Docx, [string]$Pdf)
$ErrorActionPreference = "Stop"
$w = New-Object -ComObject Word.Application; $w.Visible = $false; $w.DisplayAlerts = 0
try {
  $t0 = Get-Date; function Log($m) { "{0,6:N1}s  {1}" -f ((Get-Date) - $t0).TotalSeconds, $m }
  # open a fresh copy read-only, so a lock left by an earlier Word session cannot raise a hidden prompt
  $copy = Join-Path (Split-Path $Docx) ("_word_open_" + [guid]::NewGuid().ToString("N").Substring(0, 8) + ".html")
  Copy-Item $Src $copy
  $d = $w.Documents.Open($copy, $false, $false, $false); Log "opened"
  $d.ActiveWindow.View.Type = 3
  foreach ($s in @($d.InlineShapes)) { if ($s.LinkFormat) { $s.LinkFormat.SavePictureWithDocument = $true; $s.LinkFormat.BreakLink() } }

  Log "images embedded"
  # leave HTML mode before layout work: section breaks are not allowed in a web-page document
  $d.SaveAs2($Docx, 16); $d.Close(0); $d = $w.Documents.Open($Docx, $false, $false, $false); $d.ActiveWindow.View.Type = 3; Log "reopened as docx"
  # IEEE page: A4, 0.75 in top/bottom, 0.625 in sides
  $ps = $d.PageSetup; $ps.PaperSize = 7; $ps.TopMargin = 54; $ps.BottomMargin = 54; $ps.LeftMargin = 45; $ps.RightMargin = 45
  $full = $ps.PageWidth - 90; $gap = 18; $col = ($full - $gap) / 2

  # fonts come from the HTML styles (Times, IEEE sizes); only the font family is forced here
  $d.Content.Font.Name = "Times New Roman"
  foreach ($t in @($d.Tables)) {
    $t.Range.Font.Size = 7.5; $pf = $t.Range.ParagraphFormat; $pf.SpaceBefore = 0; $pf.SpaceAfter = 0; $pf.Alignment = 0
    $t.TopPadding = 0.5; $t.BottomPadding = 0.5; $t.LeftPadding = 2; $t.RightPadding = 2
    $t.PreferredWidthType = 2; $t.PreferredWidth = 100; $t.Rows.AllowBreakAcrossPages = $false
  }

  Log "tables formatted"
  # wide objects (tables with 5+ columns, landscape figures) get full-width one-column sections
  $spans = @()
  foreach ($t in @($d.Tables)) {
    if ($t.Columns.Count -ge 5) {
      $start = $t.Range.Start
      $prev = $d.Range([Math]::Max(0, $start - 1), [Math]::Max(0, $start - 1)).Paragraphs(1)
      if ($prev.OutlineLevel -le 3) { $start = $prev.Range.Start }
      $spans += ,@($start, $t.Range.End)
    }
  }
  foreach ($s in @($d.InlineShapes)) {
    $para = $s.Range.Paragraphs(1); $cap = $para.Next(1)
    if ($s.Width / [Math]::Max(1, $s.Height) -gt 1.6) {
      $s.LockAspectRatio = -1; $s.Width = $full
      $spans += ,@($para.Range.Start, $cap.Range.End)
    } else { $s.LockAspectRatio = -1; $s.Width = $col }
  }

  # two columns from Section I onward: break before the Index Terms paragraph
  $r = $d.Content; $bodyStart = 0
  if ($r.Find.Execute("Index Terms")) { $bodyStart = $r.Paragraphs(1).Range.End }

  $marks = @($bodyStart)
  foreach ($sp in $spans) { $marks += $sp[0]; $marks += $sp[1] }
  $marks = $marks | Where-Object { $_ -gt 0 } | Sort-Object -Unique -Descending
  foreach ($m in $marks) { $p = [int]$m; $d.Range($p, $p).InsertBreak(3) }

  Log "section breaks inserted"
  # column count per section: 1 for the title block and wide objects, 2 elsewhere
  $i = 0
  foreach ($sec in @($d.Sections)) {
    $i++; $r = $sec.Range; $wide = $false
    foreach ($t in @($r.Tables)) { if ($t.Columns.Count -ge 5) { $wide = $true } }
    foreach ($s in @($r.InlineShapes)) { if ($s.Width -gt $col + 5) { $wide = $true } }
    $n = if ($i -eq 1 -or $wide) { 1 } else { 2 }
    $sec.PageSetup.TextColumns.SetCount($n)
    if ($n -eq 2) { $sec.PageSetup.TextColumns.Spacing = $gap }
  }

  Log "columns set"
  $d.Save(); Log "saved docx"
  $d.ExportAsFixedFormat($Pdf, 17)
  "docx + pdf written: pages " + $d.ComputeStatistics(2) + ", sections " + $d.Sections.Count + ", tables " + $d.Tables.Count + ", figures " + $d.InlineShapes.Count
  $d.Close(0)
} finally { $w.Quit(); if ($copy) { Remove-Item $copy -ErrorAction SilentlyContinue } }







