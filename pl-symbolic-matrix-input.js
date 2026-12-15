window.PLSymbolicMatrixInput = function (id) {
  const matrix = document.getElementById(id);
  if (!matrix || matrix.dataset.initialized === 'true') return;
  matrix.dataset.initialized = 'true';

  const slot = matrix?.querySelector('.pl-symbolic-matrix-input-help-slot');
  // Bootstrap removes title when it initializes the native popover. Select
  // its stable data attribute instead, and preserve the existing button.
  const button = matrix?.querySelector(
    '.pl-symbolic-matrix-input-cell:last-child .pl-symbolic-input > button[data-bs-toggle="popover"]',
  );
  if (slot && button) {
    button.classList.add('pl-symbolic-matrix-input-help');
    button.setAttribute('aria-label', 'Symbolic input help');
    slot.replaceWith(button);
  }

  const keyboardButton = matrix.querySelector('.pl-symbolic-matrix-input-keyboard');
  const fields = matrix.querySelectorAll('.pl-symbolic-matrix-input-cell math-field');
  if (!keyboardButton || fields.length === 0) return;

  let activeField = fields[0];
  for (const field of fields) {
    field.mathVirtualKeyboardPolicy = 'manual';
    field.addEventListener('focusin', () => {
      activeField = field;
    });
  }

  // Preserve the current cell's selection when the pointer opens the keyboard.
  keyboardButton.addEventListener('pointerdown', (event) => event.preventDefault());
  keyboardButton.addEventListener('click', () => {
    activeField.focus();
    activeField.executeCommand('toggleVirtualKeyboard');
  });

  const updateKeyboardState = () => {
    keyboardButton.setAttribute(
      'aria-pressed',
      String(window.mathVirtualKeyboard?.visible ?? false),
    );
  };
  window.mathVirtualKeyboard?.addEventListener('virtual-keyboard-toggle', updateKeyboardState);
  updateKeyboardState();
};
